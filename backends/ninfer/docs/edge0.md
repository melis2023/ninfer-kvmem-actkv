# Edge0-145B and Edge0-120B

Edge0's models keep Qwen3.8-Flash-Next's skeleton (Gated DeltaNet, sparse attention,
hyper-connections, the n-gram embedding, the router, the shared expert and the MTP block) and
replace every text layer's 512 routed experts by latent experts: each expert belongs to one of 8
groups and computes in its group's latent width (1792 for Edge0-145B, 1280 for Edge0-120B), which a
group encoder and decoder project from and back to the model's 2560 ([the
mathematics](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen4-exp-model.html#17a-edge0s-latent-moe-text_configlatent_moe)). NInfer
runs them as a form of the Qwen3.8-Flash-Next family: the [Flash-Next guide](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)'s
options, placements and modes apply unless this page says otherwise.

The publisher releases each model as a folder that its engine (`edge0-strata`, a fork of Strata)
reads, in two expert builds:

| Release | Experts (gate/up, down) | Expert bytes | Encoder and decoder |
|---|---|---:|---|
| [Edge0-145B-NVFP4](https://huggingface.co/Edge0/Edge0-145B-NVFP4) | NVFP4, NVFP4, with per-expert FP32 multipliers | 47.6 GB | Q8_0 |
| [Edge0-145B-q3k](https://huggingface.co/Edge0/Edge0-145B-q3k) | Q3_K, IQ4_NL, with per-layer column scales | 40.1 GB | Q8_0 |
| [Edge0-120B-NVFP4](https://huggingface.co/Edge0/Edge0-120B-NVFP4) | NVFP4, NVFP4, with per-expert FP32 multipliers | 34.0 GB | Q4_0 |
| [Edge0-120B-q3k](https://huggingface.co/Edge0/Edge0-120B-q3k) | Q3_K, IQ4_NL, with per-layer column scales | 28.6 GB | Q4_0 |

Prompt chunks stage the matrix kernel's tiles through `cp.async` (`gguf_moe_matrix/<format>`,
[device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)) at every column tile, 16 to 128 columns,
for the Q4_0 and Q8_0 group encoders and decoders, the NVFP4 builds' experts and the q3k builds'
IQ4_NL down experts, where the card's profile takes them; Q3_K experts keep their own loop. The
values are those of the synchronous loop.

Every folder also holds the skeleton as a llama.cpp GGUF (6.0 GB), the n-gram table in FP8
(`ple-fp8.gguf`, 51.2 GB, the same in all four), the MTP block, the publisher's tokenizer and the base
model's Vision tower (`mmproj-BF16.gguf`, 0.9 GB, the same bytes as
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` of
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)),
which the NInfer artifacts carry too. The models are under the Edge0 Community Model License
1.0 and the Qwen license of the base model; a converted artifact is a conversion under those
licenses.

NInfer artifacts of the four releases are published with the Vision tower and without the table:
[Edge0-145B-NVFP4](https://huggingface.co/WaveCut/Edge0-145B-NVFP4-NInfer-all),
[Edge0-145B-q3k](https://huggingface.co/WaveCut/Edge0-145B-q3k-NInfer-all),
[Edge0-120B-NVFP4](https://huggingface.co/WaveCut/Edge0-120B-NVFP4-NInfer-all) and
[Edge0-120B-q3k](https://huggingface.co/WaveCut/Edge0-120B-q3k-NInfer-all). The table is published
once, as [Edge0-ngram-table-FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all)
([downloads](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#edge0-145b-and-edge0-120b)). It is the recommended table; Flash-Next's smaller
IQ4_NL table is for machines short of disk space
([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)). The commands below use their file names.

## Convert

`--model` needs the base model's configuration and tokenizer files (`config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, and for
the Vision tower `preprocessor_config.json` and `video_preprocessor_config.json`) from
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); the converter refuses a
folder whose vocabulary or merges differ from them. `--source pack=FOLDER` names the release folder,
which supplies the skeleton, the experts, the n-gram table and the MTP block; `--source vision=FILE`
names the Vision tower's mmproj, the folder's `mmproj-BF16.gguf`. `--resource` stores NInfer's
[maintained chat template](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#resources-files-and-inspection),
which accepts system messages after the first turn.

```bash
# The n-gram table once, as an artifact of its own that every Edge0 model names by digest, with a
# hot-row profile for --ngram-residency ram-hot (the published table holds the IQ4_NL table's).
python3.11 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe edge0_pack --source pack=/path/to/Edge0-120B-q3k \
  --resource ngram.hot=/path/to/flash-next.hot \
  --components ngram --device cpu --out models/Edge0-ngram-table-FP8-ninfer-v3.ninfer

# Each model without the table, with its MTP block and the base model's Vision tower.
python3.11 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe edge0_pack --source pack=/path/to/Edge0-120B-q3k \
  --source vision=/path/to/Edge0-120B-q3k/mmproj-BF16.gguf \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --components text,vision,mtp --device cpu --name Edge0-120B-q3k \
  --out models/Edge0-120B-q3k-ninferall-v4.ninfer
```

`edge0_pack` stores the encoder and decoder build the release's launcher selects;
`edge0_pack_q8` and `edge0_pack_q4` choose `latent_dense_q8.bin` or `latent_dense_q4.bin`
instead. `--components text,ngram` writes one self-contained file. Every conversion reads the
51.2 GB table once to hash its rows, since the model records the digest of the table it reads.

Every expert row, every encoder and decoder row and the table's codes are stored byte for byte as
the release holds them. NVFP4 rows keep ggml's NVFP4 blocks (`gguf_nvfp4`, [GGUF block
formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html)), and their record tails become the FP32 `expert_scales`; the Q3_K builds'
column scales become their reciprocals, one FP32 division each as `edge0-strata` computes them. The
table becomes `fp8_e4m3fn_row_fp16` rows of 160 codes with the release's global scale in every row
(exact in FP16). The MTP block's Q2_0 experts become `gguf_q2_0` blocks, its norms drop their stored
`1 + w`, and its BF16 hyper-connection matrices become Q8_0 rows, as in every Flash-Next GGUF
conversion. The Vision tower keeps the mmproj's BF16 tensors (0.9 GB), as for
[Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#convert).

## Run

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
M=models/Edge0-120B-q3k-ninferall-v4.ninfer
T=models/Edge0-ngram-table-FP8-ninfer-v3.ninfer

# One GPU with room for every expert (Edge0-120B-q3k on a 48 GB card).
./build/apps/ninfer-serve $M --ngram-table $T --max-context 32768

# The same with the Vision tower, for images and video.
./build/apps/ninfer-serve $M --ngram-table $T --vision --max-context 32768

# One GPU: the experts in pinned host memory, the most used of them cached on the GPU.
./build/apps/ninfer-serve $M --ngram-table $T --expert-residency host --max-context 32768

# One GPU and little RAM: the experts stay in the artifact's files and stream into a GPU cache.
./build/apps/ninfer-serve $M --ngram-table $T --expert-residency disk --max-context 32768

# Several GPUs dividing every layer: each GPU holds whole groups with their encoder, decoder and
# experts.
./build/apps/ninfer-serve models/Edge0-145B-q3k-ninfer-v3.ninfer --ngram-table $T \
  --devices 0,1 --tensor-parallel --max-context 32768
```

The encoder, the decoder, the labels and the scales stay in device memory under every placement:
3.74 GB for Edge0-145B (Q8_0) and 2.67 GB for Edge0-120B with Q8_0 projections, 1.42 GB with Q4_0.
`--vision` adds the Vision tower's 0.9 GB of GPU memory. Stored bytes before KV and workspace,
without the tower:

| Model | Device residency | Pinned host experts |
|---|---|---:|
| Edge0-145B-NVFP4 | about 58 GB | 47.6 GB |
| Edge0-145B-q3k | about 50 GB | 40.1 GB |
| Edge0-120B-NVFP4 | about 41 GB | 34.0 GB |
| Edge0-120B-q3k | about 36 GB | 28.6 GB |

The table is read 16 rows a token from its file, as for Flash-Next; `--ngram-residency ram` loads
all 51.2 GB, and `ram-hot` keeps the rows its embedded profile ranks first in 4 GiB of RAM
(`--ngram-ram-mib`). The published table holds the broad profile of Flash-Next's IQ4_NL table byte
for byte ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)): the same hash addresses the
same rows. With `ram-hot`, Flash-Next Q2_0 bound to the FP8 table scores the first 40 KB of
WikiText (9,234 tokens) at perplexity 2.531971, as with `disk`. Flash-Next's 26.92 GiB IQ4_NL table, the same table at lower precision, works in its
place (`--ngram-table`, [another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape))
at 0.3% to 0.9% higher perplexity ([measurements](#with-flash-nexts-table)). It is not recommended:
use it only when disk space is short.

What differs from Flash-Next:

- **Tensor parallelism** divides the groups, not the experts' rows: each GPU takes a run of whole
  groups with their encoder and decoder rows and the experts the labels assign to them. The groups
  differ in size (8 to 200 of a layer's 512 experts), so each layer cuts its runs where the experts
  before the cut come nearest each card's share of the split. Each part adds into the same
  fixed-point sums, so the routed experts' output equals one GPU's whatever the cut; the mixers
  and the shared expert divide and round per card as for Flash-Next. Tensor parallelism needs
  device experts, as for Flash-Next.
- **Host and disk experts** keep the CPU share: CPU threads compute their share of a call's missing
  experts from the GPU's quantized latent inputs, bit for bit as the GPU's vector kernel would, and
  the GPU runs the encoder and decoder of every token. Host experts' misses follow the
  [Flash-Next copy policy](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit). A call reads no
  weights ahead beside them, and their devices create no lanes
  ([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): with the copy kernel and the lanes in
  calls of one token, Edge0-120B-q3k's MTP rounds ran at 156.4 tok/s on an RTX 5090 against 165.7.
  Disk experts read ahead in calls of up to eight tokens, as Flash-Next's do: one request without
  drafts decoded at 121.8 and 115.4 tok/s in two runs against 118.8 and 115.5 without the
  read-ahead, on a host whose other tenants kept its CPU busy.
- **Prompt calls** past 2048 tokens of one call run in equal slices of the call's width, which take
  the unsliced call's kernels, so the slices store the same bits in one slice's workspace.
- **Expert profiles**: host experts fill the GPU cache at startup from Edge0's built-in routing
  profile, recorded on Edge0-120B-q3k over 48 chat, code, long-prompt and tool requests (all four
  releases share the router), not from Flash-Next's: a layer's 64 most routed experts in the two
  profiles have a third in common on average. `--expert-profile` replaces it with counts recorded
  by `--expert-profile-out`. Disk experts fill their cache as the layers route, as for Flash-Next.
  The [expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html) counts what
  Flash-Next's does.
- **Drafting**: MTP also by default with device experts and one request at a time, and with disk
  experts on a card with at least 40 GiB of memory ([below](#drafting)). The releases have no DFlash2
  drafter.

`edge0-strata` applies the decoder to each routed expert's quantized output before the router
weights add them; NInfer applies it once per routed group to the weighted sum of that group's
experts. The two agree in exact arithmetic and differ by the rounding of that one quantization
point.

## Drafting

`--spec mtp` drafts with the release's MTP block and `--lookup-ngram` by context lookup, as for
Flash-Next. `--spec dspine --draft-model PATH` drafts with a [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter
trained for the release through Flash-Next's DSpine path; Edge0 publishes none, and no DSpine
drafter has run on a latent MoE yet. Without `--spec`, an Edge0 model drafts three tokens a round
with `--draft-min-p 0.5` with host experts, as Flash-Next does, and also with device experts when
the engine serves one request at a time (`--max-concurrency 1`, the default): each layer's chain of
group encoders, latent experts and decoders makes a token's step cost enough that the verification
pays on prose as well ([measurements](#mtp)). With disk experts it drafts for one request on a single
GPU with at least 40 GiB of memory ([measurements](#mtp-with-disk-experts)). With disk experts on a
smaller card, or device or disk experts and several requests, it decodes without drafts unless
`--spec mtp` asks for them.

## Measurements

Image observations below give the meaning of the Chinese responses in English.

One A40 (48 GB, 300 W, driver 595.91.07) in a RunPod container with a 7.65-CPU quota of a Xeon Gold
6342 and 50 GB of RAM, the CUDA 12.8 `sm_86` build, November 12-13, 2026. Disk experts read the
container's disk through the page cache. Each configuration ran once.

The published Edge0-120B files hold the group encoders and decoders that Edge0 released on November
16, 2026 (`latent_dense_q4.bin`, SHA-256 `9ec1974b…`). The next two sections and the Edge0-120B rows of
the two perplexity tables measure them. Every other Edge0-120B measurement in these guides ran a
conversion of the first `latent_dense_q4.bin` (`4824fb68…`), whose matrices have the same shapes and
formats and other values, so its perplexity, texts and kept drafts differ.

### Speed by card

Edge0-120B-q3k with the FP8 table on disk in the page cache, release
[2026-12-28.8](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.8), December 28, 2026, under the
[published method](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#published-speeds): one greedy
request at a time with the release's defaults. Input and output lengths head the decode columns:

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | RAM | 31,726 MiB | 0.25 s | 1.06 s | 8.44 s | 7,700 | 7,600 | 211 | 215 | 198 | 206 |
| RTX 5090 | disk | 31,726 MiB | 0.26 s | 1.64 s | 10.9 s | 5,000 | 5,900 | 116 | 123 | 125 | 114 |

The host has a Ryzen 9 7950X, 124 GB of RAM and PCIe 5.0 x16; it ran nothing else, and the card kept
its default 600 W and unlocked clocks. With experts in RAM the MTP block drafts three tokens a
round; with disk experts a card of less than 40 GiB decodes without drafts by default, so the gap of
the disk row comes from both. RAM and disk experts gave the same answers. The other cards were not
measured with this method. The command of the RAM row:

```bash
ninfer-serve Edge0-120B-q3k-ninferall-v4.ninfer \
  --ngram-table Edge0-ngram-table-FP8-ninfer-v3.ninfer \
  --expert-residency host --max-context 65536 --max-concurrency 1
```

### First token and decode after 4,096 and 64,000 tokens

The published Edge0-120B files, NInfer-all 2026-12-24.3, `ninfer-serve` with a 65,536-token context,
one greedy request at a time, 256 new tokens, the FP8 table, one run a row, December 24, 2026. One
GeForce RTX 4090 (24 GB, 500 W, PCIe 4.0 x16) in a container with 30.7 CPUs of an AMD EPYC 7B13 and
513 GB of RAM. Host experts draft with MTP by default; the last column ran with `--spec none`:

| Release | Experts | Input tokens | First token | MTP, tok/s | Without drafts, tok/s |
|---|---|---:|---:|---:|---:|
| Edge0-120B-NVFP4 | host | 4,096 | 1.3 s | 108.3 | 65.5 |
| Edge0-120B-NVFP4 | host | 64,000 | 11.9 s | 103.1 | 67.1 |
| Edge0-120B-q3k | host | 4,096 | 1.0 s | 119.6 | 71.0 |
| Edge0-120B-q3k | host | 64,000 | 12.1 s | 116.9 | 72.5 |

The same files with their experts on disk, one GeForce RTX 5090 (32 GB, 600 W, PCIe 5.0 x16, 259 GB of
RAM, Linux, driver 620.70.06), NInfer-all 2026-12-24.5, prompts of 30 to 40 tokens for code and prose and
of about 4,096 and 64,000, one server a row, December 24, 2026. A cold row drops the model from the page
cache before each request; the others give the share of the file that the cache held. A card of 32 GB
decodes without drafts by default, and MTP here ran with three drafts and the floor 0.5:

| Release | File in RAM | Drafts | Code, tok/s | Prose | 4K | 64K | First token, 4K | First token, 64K |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Edge0-120B-q3k | cold | none | 65.7 | 85.1 | 104.5 | 90.8 | 2.2 s | 14.2 s |
| | all | none | 100.0 | 108.6 | 109.7 | 88.6 | 1.1 s | 11.6 s |
| | all | MTP | 99.6 | 95.4 | 162.9 | 93.6 | 1.3 s | 12.0 s |
| Edge0-120B-NVFP4 | cold | none | 57.0 | 80.1 | 84.4 | 76.1 | 2.6 s | 12.3 s |
| | 76% | none | 101.0 | 112.8 | 109.6 | 87.3 | 0.9 s | 9.1 s |
| | 79% | MTP | 87.8 | 93.0 | 133.8 | 88.6 | 1.1 s | 9.1 s |

Every answer is the same in all rows of a release. The drive's speed was not measured, so the cold rows
hold for that host alone.

### Perplexity

The first 40 KB of `wikitext/00.txt` in `perplexity-1m` (9,234 tokens), INT8 KV, Edge0-145B on the
A40 and Edge0-120B on the GeForce RTX 4090. Every placement that fits gives the same value:

| Release | Device experts | Host experts | Disk experts |
|---|---:|---:|---:|
| Edge0-145B-NVFP4 | does not fit | 3.067910 | 3.067910 |
| Edge0-145B-q3k | does not fit | 3.127031 | 3.127031 |
| Edge0-120B-NVFP4 | not measured | 4.232069 | 4.232069 |
| Edge0-120B-q3k | not measured | 4.301064 | 4.301064 |

On a card that runs the 120a code the NVFP4 releases' latent experts take NVFP4 activations in calls
of more than eight tokens ([NVFP4 activations](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)). On an RTX 5090 (the `cuda13.4`
build, December 1, 2026), Edge0-120B-NVFP4 with host experts, the FP8 table and INT8 KV scores the
same text at 4.745058, against 4.794105 with `--nvfp4-w4a8-int`'s `q8_1` activations, and
prefilled a 12K-token prompt at 6.95k instead of 6.85-6.86k tokens/s (one run each).

Edge0-120B-q3k with the first encoders and decoders and device experts by `--kv-dtype`: `bf16`
and `bf16p` 4.925191, `rk4v4` 4.952749,
`fp8` 4.953239, `int8` 4.964565, `k8v4` 4.966284, `nvfp4` 4.970178, `rk8v4` 4.994503. Two
tensor-parallel ranks on the one card (`--devices 0,0 --tensor-parallel`, each with whole groups
holding half of a layer's 512 experts) score 4.998407 with INT8 KV and 4.977586 with BF16 KV, 0.7%
and 1.1% above one rank, about as far as the KV formats' roundings move it; their greedy answer
follows one rank's for its first two sentences, then takes the other side of a near tie.

### With Flash-Next's table

The same text and KV with Flash-Next's IQ4_NL table in place of the FP8 table:

| Release | Experts | FP8 table | IQ4_NL table | Change |
|---|---|---:|---:|---:|
| Edge0-145B-NVFP4 | disk | 3.067910 | 3.094717 | +0.87% |
| Edge0-145B-q3k | disk | 3.127031 | 3.145938 | +0.60% |
| Edge0-120B-NVFP4 | host | 4.232069 | 4.251957 | +0.47% |
| Edge0-120B-q3k | host | 4.301064 | 4.312284 | +0.26% |

Edge0-145B's IQ4_NL values come from conversions that named the IQ4_NL table, Edge0-120B's from the
published files on the GeForce RTX 4090 with the table on `--ngram-table`. The greedy sky
answers change the wording of their last sentence and stay correct; `image_chart` answers the same.
Edge0-120B-q3k decoded the sky answer without drafts at 54.1, 55.1 and 55.1 tokens per second with
the FP8 table and 54.2, 55.0 and 55.1 with the IQ4_NL table, alternating on one pod. The IQ4_NL
table fits in RAM where the FP8 table does not: with `--ngram-residency ram` it took 27,465 MiB and
the process peaked at 29.0 GB of the container's 50 GB.

### Decode

Greedy, one request, 256 tokens at most after a 33-token prompt (an answer of 99 to 105 tokens), in
tokens per second without drafts and with MTP (three drafts, `--draft-min-p 0.5`). Each release
gives the same text with and without drafts under every placement. Host experts start with the
cache filled from the built-in routing profile: Edge0-120B-q3k's routes then hit the cache 100.0%
of the time without drafts, against 67.3% and 43.5 tokens per second on a build without the
profile. Rows marked * ran on that build, without `--draft-min-p`, while a conversion used 3 of the
container's CPUs.

| Release | Experts | Expert cache | Without drafts | MTP | Drafts kept |
|---|---|---:|---:|---:|---:|
| Edge0-145B-NVFP4 | host | 33.3 GiB | 39.5 | 59.6 | 52.6% |
| Edge0-145B-NVFP4 | disk | 33.6 GiB | 14.1 | 29.0 | 52.6% |
| Edge0-145B-q3k | host | 33.3 GiB | 42.6 | 71.1 | 59.0% |
| Edge0-145B-q3k | disk | 33.6 GiB | 16.5 | 32.3 | 59.0% |
| Edge0-120B-NVFP4 * | device | | 53.4 | 91.6 | 66.7% |
| Edge0-120B-NVFP4 * | host | 31.7 GiB | 40.5 | 65.0 | 66.7% |
| Edge0-120B-NVFP4 * | disk | 35.7 GiB | 20.1 | 40.4 | 66.7% |
| Edge0-120B-q3k | host | 26.7 GiB | 49.2 | 73.9 | 52.7% |
| Edge0-120B-q3k | disk | 35.7 GiB | 23.3 | 38.1 | 52.7% |

Disk rows depend on how much of the artifact the container's page cache holds: the same
Edge0-145B-NVFP4 run, with the same cache hits and bytes read, decoded 20.2 tokens per second
without drafts right after the conversion had written the file and 14.1 in the row above.

### MTP

Edge0-120B-q3k with device experts, 256 greedy tokens after each prompt, decode in tokens per
second:

| Prompt | Without drafts | MTP | Drafts kept |
|---|---:|---:|---:|
| Code (a parser and its tests) | 54.6 | 100.7 | 76.0% |
| Prose (the water cycle) | 54.1 | 69.1 | 43.5% |
| A 5,415-token document and a summary | 53.7 | 79.8 | 59.2% |
| Prose, two tensor-parallel ranks on the card | 50.4 | 62.2 | 45.1% |

Eight requests at once through `ninfer-serve` (160 tokens each, about 850 in all) decoded 131.9 and
148.1 tokens per second in all without drafts and 111.3 and 129.5 with MTP, so the engine drafts by
default with device experts only for one request at a time.

### MTP with disk experts

One greedy request, 256 tokens after each prompt, without the n-gram table, MTP with three drafts and
the floor 0.5, December 24, 2026. The last two prompts are documents of 4,097 and 32,026 tokens. The
ratio is the geometric mean over the prompts and, in brackets, the lowest of them. Every answer is the
same with and without drafts.

| Decode tok/s | | Code | English | Chinese | Proof | JSON | 4K | 32K | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 145B-NVFP4, A40 | without drafts | 25.5 | 32.2 | 33.7 | 34.9 | 38.8 | 40.8 | 39.9 | |
| | MTP | 37.9 | 45.2 | 40.0 | 56.2 | 77.0 | 74.4 | 57.1 | 1.54 (1.19) |
| 120B-q3k, A40 | without drafts | 26.4 | 36.0 | 37.6 | 39.3 | 45.9 | 53.7 | 52.4 | |
| | MTP | 34.1 | 45.0 | 43.7 | 58.1 | 79.5 | 76.6 | 74.5 | 1.38 (1.16) |
| 120B-q3k, RTX 5090 | without drafts | 100.2 | 109.6 | 110.2 | 114.0 | 112.2 | 111.8 | 101.7 | |
| | MTP | 88.8 | 92.5 | 88.0 | 125.4 | 174.0 | 152.3 | 122.3 | 1.08 (0.80) |
| 120B-q3k, Tesla V100 32 GB | without drafts | 15.0 | 19.9 | 21.3 | 23.2 | 27.7 | 34.0 | 26.6 | |
| | MTP | 14.6 | 19.0 | 17.7 | 25.1 | 40.4 | 36.9 | 27.9 | 1.05 (0.83) |

The A40 (48 GB) had 50 GB of RAM, less than either file, and each of its rows is one run. The hosts of
the two 32 GB cards held the file in the page cache, and their rows are the mean of two runs in the
order without, with, with, without. There MTP lost 3% to 20% on code and prose, so a card of 32 GB
decodes without drafts by default; `--spec mtp --draft-tokens 3 --draft-min-p 0.5` turns them on for
JSON, proofs and long documents.

### Vision

The four artifacts with the Vision tower, `--vision`, greedy, without drafts, 128 tokens at most,
the repository's CLI examples (`examples/cli/messages/`). Each answer is the expected one:

| Release | Experts | `image_chart` | `image_natural` |
|---|---|---|---|
| Edge0-145B-NVFP4 | disk | NIFER VISION 731 / 3 / left | the scene; mailbox 24; the sun on the right |
| Edge0-145B-q3k | disk | NIFER VISION 731 / 3 / left | the scene; mailbox 24; the sun on the right |
| Edge0-120B-NVFP4 | device | NIFER VISION 731 / 3 / left | the scene; mailbox 24; the sun on the right |
| Edge0-120B-q3k | device | NIFER VISION 731 / 3 / left | the scene; mailbox 24; the sun on the right |

Edge0-120B-q3k with device experts also answered `multi_image_compare` (2 / 3 / five-pointed star) and
`mixed_image_video` (NIFER-9, the picture's first word and the video's last number). Its
`image_chart` answer was the same with host experts and with the default MTP drafting, which kept
every draft and decoded at 100.8 tokens per second. The tower encoded a picture in 30 ms beside
device experts and in 125 to 146 ms beside disk experts. The tower changes no text: each artifact's
perplexity and greedy sky answer equal those of the text-only conversion.

### Serving

`ninfer-serve` with Edge0-120B-q3k and host experts, eight sequences, structured output on: eight
requests at once returned 845 tokens in 7.7 s, a `json_schema` request returned JSON its schema
admits, `logprobs` returned the top tokens of each position, thinking stayed on by default, and the
same 15,748-token prompt sent twice reused 15,741 cached tokens, answering in 0.54 s instead of
9.05 s.

### Against edge0-strata

The same eight greedy chat requests (128 tokens at most, the release's chat template) to
`edge0-strata` with its launch template for Edge0-120B-q3k (`--spec 4 --spec-min-p 0.5`, every
expert on the GPU) and to `ninfer-serve` with device experts. Two settings were needed to run
`edge0-strata` on this card and compare it: its all-resident verification path hung the first
decode window, as the fork's notes report on an ARM64 host, so `STRATA_VERIFY_ALL_RESIDENT=0` turned
it off; and its server adds the model card's `presence_penalty` 1.5 to greedy requests that do not
set one, so every request set it to 0.

- **Answers.** With MTP (three drafts, `--draft-min-p 0.5`), NInfer gave six of the eight answers
  token for token as `edge0-strata`, and the token log probabilities of the common prefixes differ
  by 0.02 or less on average per answer (0.21 at most). The two other answers part at near ties
  (`" from"` at -0.695 against `" of"` at -0.822 in `edge0-strata`). Without drafts NInfer's
  answers part from `edge0-strata`'s and from its own drafted ones at such ties as well: the
  verification windows round differently from one-token steps.
- **Speed.** `edge0-strata` decoded 44.2 to 76.9 tokens per second per request, NInfer with MTP
  76.1 to 118.8, the same request 1.41 to 1.74 times as fast, and NInfer without drafts 53.9 to
  54.7.

### Other GPUs

The five Op tests of the latent experts and their formats (`qwen4_exp_config`, `moe_latent_gguf`,
`moe_experts_gguf`, `linear_gguf`, `gguf_expert_cpu`) pass on each card below. A qualification
slice of each expert build (text layers 3 to 5 without the n-gram table, `tools.convert --layers
3..5`) scores the same 40 KB with INT8 KV and device, host and disk experts alike on each card (on
the A40, device experts only; the whole models above cover its placements):

| GPU | Build | Edge0-120B-q3k slice | Edge0-145B-NVFP4 slice |
|---|---|---:|---:|
| Tesla V100-SXM2 32 GB, 250 of 300 W | CUDA 12.8, `sm_70` | 12.707054 | 12.726173 |
| RTX 2080 Ti, 240 of 250 W | CUDA 13.4, `75;120a` | 12.700707 | 12.720653 |
| A40 | CUDA 12.8, `sm_86` | 12.700075 | 12.722557 |
| RTX 5090, 500 of 575 W | CUDA 13.4, `75;120a` | 12.700458 | 12.721601 |

The cards differ from the fourth or fifth significant digit on, by their kernels' roundings. The
`sm_80` and `sm_89` builds were compiled, not run. `compute-sanitizer` found no memory errors in
the 160 cases of `moe_latent_gguf` on the A40, and its racecheck found no shared-memory
hazards in them on the RTX 5090.
