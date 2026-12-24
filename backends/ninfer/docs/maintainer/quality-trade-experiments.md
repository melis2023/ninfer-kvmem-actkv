# Quality trades

The precision options of `ninfer`, `ninfer-serve` and `ninfer-perplexity`: what each stores or
computes differently, what it costs in quality and what it buys. All are off by default except the
integer prefill routes, which `--no-prefill-a8` turns off. Unless a row says otherwise the
measurements are Qwen3.8-27B (`groupwise-int`) on one RTX 3090, perplexity from
`ninfer-perplexity --quick` on `ninfer-ppl-1m-v1` (context 4,096, stride 2,048).

| option | what changes | quality | gain |
|---|---|---|---|
| `--embedding-q4` | token embedding stored as Q4 G64 at load | 4.346413 → 4.343738 (−0.062%, noise) | −644 MiB of weights, about 24K tokens of `rk8v4` context |
| `--embedding-q6` | token embedding stored as Q6 G64 | Qwen3.6-35B-A3B: +0.035% | −341 MiB (27B), −143 MiB (35B-A3B) |
| `--lm-head-q6` | output head stored as Q6 G64 | +0.012% | −341 MiB, about 13K tokens |
| `--lm-head-q4` | output head stored as Q4 G64 | **+0.693%**, greedy text parts within ~50 tokens | −644 MiB; +3% aggregate decode at eight lanes |
| `--mtp-experts-q4` | Qwen3.6-35B-A3B: the MTP layer's routed experts in the text layers' formats | none scored (drafts are verified); acceptance 61.2% → 60.6% | about −350 MiB, two rungs of context |
| `--gdn-state-fp16` | GDN recurrent state stored as FP16 between steps, computed in FP32 | no perplexity change; per-step state drift at most 0.34% | halves every StateImage (27B: 147 → 74.5 MiB); +2% aggregate decode at eight lanes |
| `--prefill-cublas` | wide prefill GEMMs as int8 weights with one scale per row through cuBLAS | +0.156% (+0.072% with `--no-prefill-cublas-projections`) | prefill 43-83% faster; workspace 155.6 → 661.2 MiB at chunk 4096 |
| `--fast-prefill` | Qwen3.5 core: `--prefill-cublas`. Mistral 5: Q8_0 weights and Q8_1 inputs on the integer kernels where faster, E4M3 experts on E4M3 cards and int8 experts on Ampere. Muse Glimmer on Ada: a prompt's NVFP4 blocks on the int8 tensor cores | Nano, RAM experts: RTX 5090 4.361330 → 4.364957 (+0.083%), RTX 3090 4.361083 → 4.359522 (−0.036%). Muse, RTX 4090: 1.795575 → 1.795883 (+0.017%) | Nano: first token of a 64,000-token prompt 19% sooner on an RTX 5090, 18% on an RTX 4090, 18% on an RTX 3090, 22% on a Tesla P40, about the same at 4,096; workspace +0.19 GiB. Muse: 21% less time to the first token of 64,000 tokens on an RTX 4090; workspace +44 MiB |
| `--gguf-shared-scales` | GGUF weights: one activation scale per 128 values in dense products of more than 64 columns | Muse Glimmer IQ3_XXS, RTX 3090: 5.048212 → 5.048401 (+0.004%) | prompts 4-6% faster from 4,066 tokens: 64,000 tokens on the RTX 3090 41.8 → 39.4 s, on the RTX 4090 19.7 → 18.5 s |
| `--int4-w4a8` | Muse Glimmer's packed INT4 weights: INT8 activations with one scale a token instead of BF16, in the text blocks and the head | RTX 4090: 4.861651 → 4.879279 (+0.36%) | [prompts twice as fast](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4): 64,000 tokens on the RTX 4090 35.1 → 18.1 s, on the RTX 3090 71.8 → 37.9 s; decode with the default drafts at 4,066 tokens 89.1 → 117.4 and 78.7 → 105.3 tok/s |
| `--mlp-a8-decode` | MLP gate/up at 16-32 verify columns with int8 activations | oracle bound 0.008-0.037 relative L2; perplexity cannot see it | +1.3% aggregate decode at eight lanes |
| `--no-prefill-a8` | returns full prefill tiles to their A16 routes | the integer routes cost +0.004% | the integer routes prefill 49-67% faster |

`--embedding-q4` and `--embedding-q6`, and `--lm-head-q4` and `--lm-head-q6`, are mutually
exclusive. A Q6 flag is a no-op where the artifact already stores Q6 (the Qwen3.6-27B embedding and
head, the Qwen3.6-35B-A3B head; the head flags are rejected on that model).

## Vocabulary transcoding

`src/artifact/transcode.{h,cpp}` requantizes a row-split `q8_g32_fp16` payload into a narrower
group-64 row-split encoding on the host while the weights load. The binder plans the target
encoding's size, so the arena shrinks, and the materializer writes the target bytes before anything
else (bindings, the overlay eviction mirror) observes the tensor. Each group's FP16 scale is the
best of 25 clipping ratios of `absmax / qmax` in [0.70, 1.18], so a group is never worse than
round-to-nearest. It is multi-threaded and adds a few seconds to load.

- The embedding of the 27B quantizes for free; the 2048-wide embedding of the 35B-A3B does not:
  `--embedding-q4` costs it +0.36%, about what NVFP4 KV costs, so `--embedding-q6` is the option
  there.
- `--lm-head-q4` and `--lm-head-q6` are rejected with DFlash and DFlash2, whose candidate top-k reads
  the stored head directly.
- Measured before the Q6 vocabulary-head small-T kernels existed, `--lm-head-q6` cost 2-5% of
  one-lane decode; the device profiles now route the Q6 head, and that cost has not been measured
  again.
- Overlay Vision borrows its exclusive encode window from the evict-ranked weights (head,
  embedding, draft head, MTP), so they must cover one window. On the 35B-A3B a smaller embedding
  can fall below the 960 MiB window of `--vision-max-merged 16384`; startup then refuses and names
  the ways out (a lower `--vision-max-merged`, `--vision-residency resident`, or dropping a flag).
  The eviction mirror is captured after transcoding, so overlay windows restore transcoded bytes.

Qualification: `ninfer_vocabulary_transcode_test` checks the codec against an independent decoder
and routes transcoded 248320x5120 heads through `ops::linear` at T = 1..32; `ninfer_embedding_test`
qualifies the Q4 gather at [248320,5120] and [248320,2048] against an FP64 oracle, CUDA Graph
replay included.

## FP16 GDN state

The 27B's GDN recurrent state is 48 layers x 48 heads x 128 x 128 FP32, 147 MiB per sequence slot,
read and written every round. With `--gdn-state-fp16` the recurrence still computes in FP32 and only
the stored state between steps is rounded: the four recurrent kernels (direct, batch update,
record, replay fold) are templated on the storage type and round after every token, so a call of
several tokens, a verification and the fold of its accepted tokens give what one call a token
gives. The chunked prefill kernels keep their FP32 interface with the wrapper staging FP16 through
an FP32 workspace, so a prompt step rounds once, at its end.

Perplexity scores through prefill, which rounds the state only at chunk boundaries, so it cannot
clear this option alone. `ninfer_gdn_state_fp16_test` runs 4,096 synthetic decode steps through the
real Op with FP16 against FP32 state: the worst relative error is 0.339% at width 1 and 0.219% at
width 4, flat over the run rather than growing. Greedy output on a real prompt was byte-identical.

Qwen3.8-Flash-Next and Qwen4 take the same option: a Qwen4-35B-A3B sequence keeps 30 layers x 32
heads x 128 x 128, 60 MiB in FP32. Its perplexity with the state rounded after every token and the
decode speeds are in [Concurrent decoding](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#concurrent-decoding).

## Integer activations

The integer prefill routes (`src/ops/common/rowsplit_a8_mma.cuh`) quantize activations per token
and 64-column group and run `mma.m16n8k32.s8`; they are on by default because their cost is inside
run-to-run noise (+0.004%) and their FP64 oracle bound is 0.010-0.020 relative L2 against the
0.04 allowance A8 activation compute is held to. A per-token scale, as Marlin-class kernels use,
would be about 20% faster but reaches 0.129 relative L2 on outlier-heavy inputs.

`--prefill-cublas` goes further for wide prompts: the weights are materialized as int8 with one
scale per row and the GEMM runs in cuBLAS. cuBLAS reduces over the whole of K, so the per-group
scales are lost; equalizing the activation channels (a per-channel scale folded exactly into the
weights) is what keeps the cost at +0.072% for the MLP and output projections instead of +0.474%.
It wants a large `--prefill-chunk`, since its dequantization pass is weight-sized and its GEMM
token-sized; the trade-off per chunk is in `src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.h`.

`--mlp-a8-decode` extends the integer gate/up route to the 16-32 columns a batched verification
round reaches (eight lanes of four MTP columns is 32); narrower widths stay on the BF16 small-T
kernel, which is faster there. Perplexity scores the prefill phase and never reaches this
verify-phase route, so its evidence is the oracle bound and output comparison at eight lanes. The
kernel's measurements and rejected variants are in the header of
`src/ops/linear/q4/q4_small_t_mma_i8.cuh`.

## Fast prefill

`--fast-prefill` turns on the lossy prompt routes a family offers beyond its defaults. A
Qwen3.5-core model takes `--prefill-cublas` with its projections, at that option's cost (above):
Qwen3.8-27B on an RTX 3090 with the default chunks prefilled 4,235 tokens at 2,290 tok/s instead of
1,640 and 68,622 at 1,520 instead of 1,220, with 368.2 MiB of workspace instead of 150.8, and scored
the same perplexity as `--prefill-cublas` (4.352095, `--quick`). The GGUF families (Gemma 4, Flint,
DeepSeek-V4.1, Inkling 2 and the Flash-Next family's GGUF conversions) already round a prompt's
inputs to Q8_1; they and Dexter keep their routes. So do the Flash-Next family's NVFP4 experts,
whose int8 route (`--nvfp4-w4a8-int`) changes decode too.

In Mistral 5 Nano, and in Flash, which runs the same code, a prompt call's products of the text
layers' matrices with BF16 outputs round each matrix to ggml Q8_0 blocks (32 int8 values and an FP16
scale) when the layer first needs it, and each input row to Q8_1, and run on the integer MMQ kernels
that the GGUF families' prompts use. A long prompt that runs layer by layer rounds a layer's
matrices once for the whole span. The router's FP32 products, the latent expand projection (768
inputs, not whole groups of 512), the head, the MTP block, the vision tower and every decode or
verification call keep their routes. So do Volta and Turing cards, which multiply a prompt's
matrices on their FP16 tensor cores, and the A100 class (sm_80) and RTX A6000 (sm_86), which keep
BF16. The integer kernels were slower on these cards. The rounded matrices
of one layer, the Q8_1 inputs and an FP32 plane of 64 MiB take 0.19 GiB more workspace (4.57 → 4.76
GiB), which an elastic expert cache gives up.

On a card with E4M3 tensor cores (sm_89 and Blackwell) a prompt call's routed experts run as plain
m16n8k32 E4M3 products that sum in FP32 as well (`experts_e4m3.cu`). A weight block enters as its
E2M1 codes times 2^(its E8M0 exponent − its row's largest + 6) in E4M3, exact while the block lies
within 11 binades of the row's largest scale and rounded to E4M3 subnormals below; the row's factor
joins its sums at the end. A token's inputs enter as E4M3 values of one FP32 scale, their largest
magnitude over 448, and the squared ReLU's middle, rounded to BF16 as the default route stores it,
as E4M3 values without a scale. The codes and the scales take the place of the BF16 middle, so the
workspace does not grow. In a lab microbenchmark on random MXFP4 banks (2,048 and 8,192 tokens,
uniform routes and two recorded layers' routes) the up and down products took 0.59-0.69x the
default route's time on an RTX 4090 and 0.68-0.74x on an RTX 5090, 4.1% from the BF16 route's
products in relative RMS. Blackwell's block-scaled form (kind::mxf8f6f4: the stored codes with their
E8M0 scales, the inputs and the middle in E4M3 with a scale every 32 values) came as close and was
0-7% slower.

On Ampere (sm_86, sm_80) a prompt call's routed experts run as
m16n8k32 int8 products that sum exactly in int32 (`experts_i8.cu`). A weight block enters as its
E2M1 codes doubled, -12 to 12, times 2^(its E8M0 exponent − its group's largest + 3): exact while
the block lies within three binades of its group's largest scale, rounded half up four to seven
binades below and zero further down. A group is a whole up row (768 values) or 128 columns of a
down row; its int32 sums join FP32 sums times its factor and the input's scale. A token's inputs
enter as int8 values of one FP32 scale, their largest magnitude over 127, and the squared ReLU's
middle, rounded to BF16 as the default route stores it, as u8 values with an FP32 scale a pair
and 128 rows, their largest over 255. In the release's routed experts (layers 3, 14 and 30) every
block of an up row and 99.99% of the down groups' blocks lie within three binades of their
group's largest. The codes and the scales take the place of the BF16 middle, so the workspace
does not grow. In the lab microbenchmark the up and down products took 0.74-0.78x the default
route's time at 8,192 tokens and 0.93-0.97x at 2,048 on an RTX 3090, and 0.83-0.87x and
0.74-0.91x on an A100 PCIe engineering board with 126 SMs (a retail card has 108), 1.1-1.5% from
the BF16 route's products in relative RMS. A factor a 128 up columns came 1.0-1.3% off and took
0.80-0.82x; staging the factors with cp.async, a magic-number fold into FP32, byte-selector codes
and sixteen warps a block (1.03-1.11x at 2,048 tokens) were slower. On the RTX 4090 the int8
route took 0.68-0.75x and the E4M3 one 0.60-0.69x, so the cards with E4M3 tensor cores keep
E4M3. Volta, Turing and Pascal keep their routes.

One `ninfer-serve` request at a time, RAM experts, drafts off (`--spec none`), a 65,536-token
context, 256 new tokens, the same prompts in every run and the card's default power limit; the
first token as the client saw it:

| Card | Input tokens | Default | `--fast-prefill` |
|---|---:|---:|---:|
| RTX 3090, 350 W | 4,096 | 1.45 s | 1.44 s |
| | 64,000 | 17.84 s | 14.64 s |
| RTX 4090, 450 W | 4,096 | 1.42 s | 1.41 s |
| | 64,000 | 8.77 s | 7.20 s |
| RTX 5090, 575 W | 4,096 | 0.53 s | 0.52 s |
| | 64,000 | 5.80 s | 4.69 s |

With the integer text layers alone the RTX 3090 reached the first token of the 64,000-token prompt
in 15.73 and 16.22 s (two runs around the two with the int8 experts), the RTX 4090 in 8.18 s and
the RTX 5090 in 5.36 s (1.45, 1.42 and 0.53 s at 4,096 tokens). Decode after the prompt moved by
less than 1.5% either way (76.9-79.2 tok/s on the RTX 3090, 99.4-101.4 on the RTX 4090,
166.4-169.7 on the RTX 5090); the lossy prompt changes the text that follows.

On the RTX A6000 the first device keeps the dense projections in BF16 and skips the Q8
workspace. This applies to both Mistral 5 sizes. The measurement below used NemoChonk Nano
95B A7B Preview MXFP4 v4 on Linux with CUDA 13.1.115, 300 W per card. Each `ninfer` run used the
same synthetic 80,843-token chat prompt, 131,072 context, MTP with two drafts, lookup length
eight, low reasoning effort and 256 greedy output tokens. Times cover text prefill only.
Two cards split device experts 0.15,1.0. The IOMMU used DMA-FQ, so the engine staged transfers
through host memory even with NVLink. The single card used host experts. The two middle
configurations isolate each conversion in a measurement build.

| Dense | Experts | Two cards | One card | GPU 0 workspace, two / one |
|---|---|---:|---:|---:|
| BF16 | BF16 | 13.6 s | 17.9 s | 3.93 / 4.14 GiB |
| Q8 | BF16 | 14.9 s | — | 4.20 / — GiB |
| BF16 | int8 | 13.1 s | 16.9 s | 3.93 / 4.14 GiB |
| Q8 | int8 | 14.6 s | 18.5 s | 4.20 / 4.40 GiB |

The RTX 3090 shares compute capability 8.6 but gains from Q8, so it retains both conversions.
The expert conversion alone still changes prompt arithmetic and remains opt-in.

On the A100 PCIe engineering board (126 SMs, 250 W), where the option changes only the routed
experts, the first token of the 64,000-token prompt came after 9.35 and 9.39 s with the int8
experts against 9.68 and 10.15 s with BF16 ones, and of the 4,096-token prompt after 0.82 and 0.84
s against 0.84 and 1.69 s, in the order BF16, int8, int8, BF16 (the last run was the slow one at
both lengths).

A Tesla P40 (250 W), which multiplies a prompt's matrices in FP32 by default, ran one `ninfer`
request with 16 new tokens twice each with disk experts (its host had 31 GB of RAM) and a lab build of the change: a
64,000-token prompt read at 537 tok/s both times instead of 440 and 439, the first token after 119
s instead of 146 s, and a 4,096-token prompt at 336 and 309 tok/s instead of 292 and 313, with 4.82
GiB of workspace instead of 4.64.

The cards that keep their text layers' routes, measured with the integer kernels forced on (the same `ninfer` request,
every answer the same). The A100 and the V100 ran a lab build with CUDA 12.9 twice each, and the
runs agreed within 1%:

| Card | Input tokens | Default | Integer kernels |
|---|---:|---:|---:|
| A100 PCIe 40 GB, 250 W | 4,096 | 0.84 s, 4,900 tok/s | 0.96 s, 4,270 tok/s |
| | 64,000 | 11.5 s, 5,560 tok/s | 14.6 s, 4,380 tok/s |
| Tesla V100 SXM2 32 GB, 300 W | 4,096 | 2.6 s, 1,580 tok/s | 2.7 s, 1,520 tok/s |
| | 64,000 | 37.4 s, 1,710 tok/s | 42.1 s, 1,520 tok/s |
| Quadro RTX 6000, 250 W | 4,096 | 3.4 s, 1,190 tok/s | 3.4 s, 1,190 tok/s |
| | 64,000 | 40.7 s, 1,570 tok/s | 41.3 s, 1,550 tok/s |

The Quadro RTX 6000 rows are means: two runs of each at 4,096 tokens with the release build that
still took the integer kernels on Turing (CUDA 13.4), four of each at 64,000 in the order default,
integer, integer, default, twice, with the lab build. That card slowed itself as it heated to 82 °C: the 64,000-token runs went from 2,080 to
1,390 tok/s whatever their route, and the rates of neighbouring runs differed by 1 to 3%.

`ninfer-perplexity --quick` on the RTX 5090 with RAM experts gives 4.361330 without the option and
4.364957 with it (+0.083%): `english_reference` 5.9022 → 5.9100, the long English text 7.1690 →
7.1760, `chinese_reference` 4.5411 → 4.5476, `ninfer_code` 1.75413 → 1.75319; it scored 635 tok/s
against 627. Its 4,096-token windows round each layer's weights again for every
window. The integer text layers alone, with an earlier build, gave 4.359620 against 4.361188. On the RTX 3090 with RAM experts it gives 4.361083 without the option and 4.359522 with it
(−0.036%): `english_reference` 5.8999 → 5.8993, the long English text 7.1683 → 7.1674,
`chinese_reference` 4.5416 → 4.5393, `ninfer_code` 1.75434 → 1.75313; the integer text layers with
the BF16 experts gave 4.360495.

Earlier int8 forms were slower. Int8 inputs through the GGUF MXFP4 kernels took a 64,000-token
prompt 23.1 s against 19.6 on the RTX 3090, and an int8 form of the grouped expert kernel took
21.1 ms against 23.5 for one layer's 8,192 tokens on the RTX 3090, but 7.8 against 7.3 on the RTX
5090 and 24.5 against 23.4 on the RTX 5070. In the lab microbenchmark above, FP16 products with
FP16 sums took 0.88-1.02x the default route's time on an RTX 3090, 4090 and 5090, and int8 ones with
a scale every 32 columns 0.88-1.03x: the FP32 sum of every 32 columns took a third of the up
products' time (without it 7.06 instead of 10.59 ms on the RTX 3090), which the larger groups
above save.

Qualification: `q8_rows` in `ninfer_mistral5_kernels_test` checks the Q8_0 rounding byte for byte
against ggml's reference rounding; on an E4M3 card its grouped expert calls check the E4M3 route
against an FP64 oracle of the same input and middle roundings (each middle code between the codes
of the oracle's sum plus and minus 1e-3 of its magnitudes' sum, the down products within that
bound or 0.8%), and on the RTX 30 series and the A100 class the int8 route against an exact
oracle of the same codes: every token's scale and input code exactly, each middle scale and code
within the codes of the oracle's sum plus and minus 1e-6 after the activation, and the down
products byte for byte against the FP32 sum of the exact integer group sums in the kernel's order
(a test case spreads its blocks' scales over twelve binades, so the route rounds and drops some); the integer products are the GGUF families' qualified MMQ
kernels; the perplexity A/B above covers the composition.

In Muse Glimmer on Ada cards (`sm_89`), a prompt pass multiplies the blocks' NVFP4 matrices (whole
tiles of 128 rows and 64-value groups) on the int8 tensor cores, the route `--nvfp4-w4a8-int` takes
for every pass; the head, decode and verification calls keep their routes. On an RTX 3090 the
default W4A16 route prefilled faster, and Blackwell's default W4A4 MLPs are faster still, so other
cards keep their routes. The int8 route takes 44 MiB more workspace (861 → 905 MiB on the RTX 4090).

One greedy `ninfer` request with 128 new tokens, `--max-context 65536 --spec none`, the card's
default power limit, CUDA 13.4.3 build for `75;80;86;89;120a`, December 19, 2026:

| Card | Input tokens | Default | Int8 prompt passes |
|---|---:|---:|---:|
| RTX 4090, 450 W | 4,097 | 1.7 s, 2,370 tok/s, decode 68.2 | 1.3 s, 3,060 tok/s, decode 67.2 |
| | 64,000 | 28.9 s, 2,220 tok/s, decode 65.0 | 22.7 s, 2,820 tok/s, decode 64.1 |
| RTX 3090, 350 W | 4,097 | 2.9 s, 1,400 tok/s, decode 54.6 | 3.1 s, 1,340 tok/s, decode 55.0 |
| | 64,000 | 49.6 s, 1,290 tok/s, decode 49.2 | 52.7 s, 1,210 tok/s, decode 49.2 |

The RTX 3090 ran each three times; the runs agreed within 1%. `--nvfp4-w4a8-int`, which takes
the int8 route in decode too, prefilled as the int8 column there and decoded at 59.9 and 53.6 tok/s.
`ninfer-perplexity` over 63,260 tokens of WikiText scored 1.795575 by default and 1.795883 with the
option on the RTX 4090 (+0.017%), and 1.795628 and 1.795795 on the RTX 3090 (+0.009%).

## Shared activation scales

A GGUF product reads its activation as ggml's `q8_1` numbers: 32 values share the scale max|x| / 127.
The tile loop multiplies each partial sum of a tensor core by such a scale and adds it in FP32, four
times per 128 values. `--gguf-shared-scales` gives the 128 values one scale, max|x| / 127 over all of
them, and the kernel adds the sums of 128 values first and applies the scale once
(`ggml_cuda_mmq_get_shared_vec_dot`). Formats whose weight scale also covers the 128 values
(PTQ1_0, Q6_K) add up in INT32. Q3_K, IQ2_XS and IQ2_S hold a scale per 16 weights that is a
small integer times the block's: their loaders keep the two apart, and the integers enter the INT32
sum. The other formats add FP32 products with the weight scale. Q2_K, whose activation has a layout of
its own, and MXFP4 and NVFP4 have no such form, and dense IQ1_M matrices have no matrix kernel.

The activation keeps its layout, so every other kernel reads it unchanged. The option takes effect in
dense products of more than 64 columns: 64-column tiles gained 0-3% in the lab, and a prompt's
routed experts seldom reach 128 columns each. It needs the integer tensor cores of Turing and newer.

Muse Glimmer IQ3_XXS, one request at a time with an F16 cache and the default drafts, two runs a
cell within 0.4% of each other, the first token as the client saw it:

| Card | Input tokens | Default | `--gguf-shared-scales` |
|---|---:|---:|---:|
| RTX 4090, 450 W | 225 | 0.115 s | 0.111 s |
| | 4,066 | 1.19 s, 3,410 tok/s | 1.12 s, 3,640 tok/s |
| | 63,994 | 19.7 s, 3,240 tok/s | 18.5 s, 3,450 tok/s |
| RTX 3090, 420 W | 225 | 0.205 s | 0.199 s |
| | 4,066 | 2.41 s, 1,680 tok/s | 2.31 s, 1,760 tok/s |
| | 63,994 | 41.8 s, 1,530 tok/s | 39.4 s, 1,625 tok/s |

`ninfer-perplexity --quick` on the 3090 over 371,110 tokens of `ninfer-ppl-heldout-2026-09-v1`:
5.048212 by default, 5.048401 with the option.

The kernels alone, one 39,936 x 6,656 matrix times 1,024 columns, the faster of the synchronous and the
asynchronous tile loop, µs without and with the option:

| Card | IQ2_S | IQ3_XXS | Q3_K | IQ4_XS | Q4_K | Q5_K | Q6_K | Q8_0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 2,722, 2,401 | 2,092, 1,973 | 2,444, 2,242 | 1,957, 1,813 | 2,040, 1,885 | 2,216, 2,033 | 2,475, 2,370 | 2,064, 1,936 |
| RTX 3090 | 5,474, 4,797 | 4,234, 4,022 | 5,347, 4,900 | 4,192, 3,813 | 4,458, 4,114 | 4,725, 4,129 | 5,353, 4,790 | 4,440, 4,160 |

Over the 17 formats with the form and five matrix sizes at 128 and 1,024 columns the kernels took on average
0.94 of the default time on the RTX 3090, at best 0.83; `IQ4_XS` at 6,656 x 19,968 took 1.04.

The kernels are separate instantiations. A switch inside the default kernel made that kernel 2.6 times
as slow on the RTX 3090 (IQ3_XXS, 39936x6656, 1,024 columns: 10,873 us instead of 4,170).

A mixture-of-experts model runs few dense products of that width. Qwen4-35B-A3B GSQ-RCO Q3_K on the RTX
4090, first token by default and with the option: 4,063 tokens 0.332 and 0.331 s, 63,987 tokens 5.11 and
5.11 s.

A calibration at startup (`--device-profile calibrate`, or a card without a profile) times the default
kernels, so its saved routes serve runs with and without the option.

Qualification: `ninfer_linear_gguf_test` checks every format at 9 to 257 columns against the FP64
oracle with the option on, within the bounds of the default products.

## Ada FP8 activations (sm_89)

Every build with `89` includes the E4M3 tensor-core A8 route for `FP8_E4M3FN_ROW_BF16`
weights. Ada uses A16 activations by default. At run time, `--ada-fp8` permits A8
activations on Ada where the artifact allows them. Each of the five registered shapes gates
by measured token width, and the TMA A8 route
stays `120a`-only. The numerics are the 120a path with its `ue8m0` scaling: per-token activation
scale (amax/448) times the stored row scale, applied in the epilogue in FP32.

On a 48 GB RTX 4090 the [Linux comparison](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html#linux-scoring-comparison)
with the same binary and the flag off and on scores 1,180 and 2,251 tokens/s on
`ninfer-ppl-1m-v1` in quick mode. Perplexity rises from 4.273506 to 4.280909 (+0.173%).
The largest increase is +0.287% on English long-form text. The flag defaults to off.

The separate Windows reference measurements use a modified 48 GB RTX 4090 with
`Qwen3.8-27B-FP8`, all 513 stored A8 permissions enabled and `int8` KV.

| | A16 route | A8 route | change |
|---|---:|---:|---:|
| quick (261,167 tokens) | 4.27347 | 4.28013 | +0.156% |
| full (1,044,557 tokens) | 4.56226 | 4.56786 | +0.123% |

worst of the four full-corpus domains +0.246% (`chinese_reference`). The gain on that workload:
1.28k → 2.99k scoring tokens/s (2.33×); at the Op level 1.3–3.4× on the K=5,120 GEMMs from
T=32 up, and 1.86× at T=5–8 on 34816×5120, where the A16 route is pathologically slow and the
width gate keeps A8 on (the DFlash2 verify width). The measurements, the per-width schedule
selections and the width gates are on the
[RTX 4090 FP8 A8 page](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html).

Qualification: the e4m3 fragment and codec tests against an independent FP32 accumulator (bound
2^-10 of magnitude), the five production shapes through their real dispatch against the same
oracle, and the perplexity A/B above. The A16 build for the comparison is a full reconfigure with
the option off, verified by the macro's absence from its compile commands.
