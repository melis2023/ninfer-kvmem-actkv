# GGUF block formats

NInfer serves GGUF releases that give every tensor its own ggml quantization type, such as
ISTA-DASLab's [GSQ-RCO models](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF),
without converting their weights to another format. The converter recipe `qwen3_8_27b_gguf` copies
each quantized tensor's blocks of a Qwen3.8-27B release into the artifact unchanged (see
[weight conversion](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#a-mixed-precision-qwen38-27b-gguf)), and the runtime
multiplies them in place. The Qwen3.8-Flash-Next releases convert the same way with
`qwen3_8_flash_next_gguf`, their routed experts kept as expert-major banks
([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)), and a Muse Glimmer 1.5 GGUF with
`muse_glimmer_gguf` ([Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gguf-blocks)).

## Formats

Every block type llama.cpp multiplies has a kernel or an exact conversion. Twenty-four are stored as
they are: `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`,
`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` and `IQ4_XS`; `Q2_0`, `Q4_0` and `Q5_0`; `Q4_1` and `Q5_1`,
which hold an offset beside the scale (llama.cpp's Q4_1 files, and tensors of many Q4_0, Q4_K_M and
smaller files whose importance ratings are high); `Q1_0`, one sign bit a value; `MXFP4`, the
routed experts of DeepSeek-V4.1's DSpark GGUF drafter; and `NVFP4` (64 values in four groups of
16 E2M1 codes with a UE4M3 scale each), the routed experts of the [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html) NVFP4 releases;
and PrismML's `PTQ1_0` (128 ternary values in 28 bytes, five base-3 digits a byte and one binary16
scale), the [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#ternary-bonsai-2-and-25-27b) PTQ1_0 release,
dense products only; stored as the `gguf_*` formats of the `gguf_blocks_v1` layout
([tensor formats](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#36-gguf-block-formats),
[storage layouts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html#6-gguf_blocks_v1)). A projection may mix types:
the parts of a fused projection that share a type are multiplied together, the others one by one
against the same activation. A layer's gate and up matrices, dense, shared or routed, may have
different types too: routed experts whose types differ are stored as two banks (`gate` and `up`) in
place of the joined `gate_up` one, and run as two products whose result has the joined product's
bits.

`BF16`, `F16` and `F32` matrices, routed-expert banks included, are stored as BF16 words and
multiplied by the BF16 activation with FP32 sums. An `F16` or `F32` matrix with a value that BF16
does not hold stops the conversion. A block with BF16 experts keeps its calls' activations in BF16.
A token table may have any stored type: its rows are decoded as they are read.

The converter reads three more types as another one that holds the same values, bit for bit:

| GGUF type | Stored as | Why the values are the same |
|---|---|---|
| `TQ1_0`, `TQ2_0` (256 ternary values, one binary16 scale) | `Q2_0` | the codes -1, 0 and 1 exist in Q2_0, and each of its four 64-value blocks repeats the scale |
| `PTQ1_0` in routed-expert banks | `Q2_0` | the same, two blocks for 128 values; dense PTQ1_0 matrices keep their blocks |
| `F8_E4M3` | BF16 | BF16 holds every finite E4M3 value |

`Q8_1`, `Q8_K`, `I16` and `F64` tensors stop the conversion with their name: llama.cpp has no product
for weights of these types. A format being supported does not add a model architecture: the GGUF must
be of a [supported model](https://iamwavecut.github.io/ninfer-all/docs/models.html).

## Products

Every product quantizes its BF16 activation to ggml's `q8_1` numbers, one scale and one sum per 32
values, as llama.cpp does, and accumulates in FP32; the weights' represented values are exactly
those of `ggml-quants.c`. The vector kernel stores both in binary16, as does the matrix kernel for
the types whose products read the sum (Q4_K, Q5_K, Q4_1, Q5_1 and IQ1_S among them): a 32-value block whose
largest magnitude passes 127 × 65,504 (about 8.3 million) overflows such a scale, and one whose sum
passes 65,504 overflows the sum. Flint's routed SwiGLU
products reach the second limit, so its executor scales them ([F16 activation
sums](https://iamwavecut.github.io/ninfer-all/docs/flint.html#f16-activation-sums)).

- **Up to eight columns** (decode, speculative verification, small batches; `PTQ1_0` up to 20 on
  sm_80 and newer), the vector kernel
  (`src/ops/linear/gguf/ggml_bridge_vec.cuh`) decodes each 32-value slice of a row once into int8
  words and dots it with every column. A warp owns two rows (four in routed expert products whose
  slices are not a whole number of 32): lane `l` adds slices `l`, `l + 32`, ... and the warp then
  sums its lanes. When
  a row's slices are not a whole number of 32, the rows' last slices spread over all lanes and
  each product returns to the lane that adds it, so the sums keep their bits while no lane waits
  idle (every format but `Q2_K` and `IQ2_XS`, whose slices keep to the lane loop). A `[gate; up]`
  pair of one type is one launch that writes `silu(gate) * up`. A layer's separate products of one
  input format (Inkling's query, gate, relative, key and value rows; Gemma 4's and Flint's query, key and value parts; the Qwen3.8-27B's
  5120-wide inputs) share launches of up to four products and 10 blocks per SM by block type, K and
  row size, whatever products of other types lie between them, each product's rows computed as
  alone, so the outputs are the same bits. Below sm_90 the products at the 27B's widths (K = 5120,
  6144, 10240 and 17408) in `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_K` and
  `Q4_K` take kernels compiled for their K; on sm_90 and newer the kernel of a runtime K is faster
  and takes them (there the compiled `IQ3_XXS` kernel at K = 17408 holds 248 registers a thread, two
  blocks per SM). On an RTX 5090, greedy decode of the 27B in IQ3_S went from 108.3 to 109.3-109.4
  tok/s, both orders, with the same tokens; at the runtime K an RTX 4090 ran 68.4-68.8 against 69.4
  and an RTX A5000 45.1 against 46.3-46.5. On an RTX 5090, greedy decode of the 27B in IQ3_S ran
  105.9 tok/s with only neighbouring products sharing and 106.7 with these launches, Inkling 2 Mini
  224.3 and 226.0, in both orders; Gemma 4 26B-A4B ran 439.0 and 439.1 (438.8 in the reverse order),
  and Flint 422.1 and 421.9 (421.7). In a graph captured on an sm_90+ device the launches
  of one input's groups run as parallel branches of the graph, the group of fewest rows first; below
  sm_90 they keep their order, since an RTX 3090 ran Inkling 2 2.6% and 4.0% slower with branches.
  On an RTX 5090, greedy decode of the 27B in IQ3_S went from 105.7-106.1 to 107.9 tok/s and
  Inkling 2 Mini from 224.0 to 226.2-226.4, both orders, with the same tokens; Ternary Bonsai 2.5
  27B ran 189.0-189.1 either way. A Qwen3.5-core GDN layer's output gate (`z`) products that read
  the norm's `q8_1` take a branch of the captured graph on every architecture
  (`core/graph_branch.h`): the branch forks from the start of the layer's query, key and value
  products and joins before the gated norm, so they run beside the convolution and the recurrence.
  Greedy decode of the 27B in IQ3_S went from 108.4 to 109.9-110.0 tok/s on an RTX 5090, from
  69.0-69.3 to 69.8-70.2 on an RTX 4090 and from 46.8-46.9 to 47.4 on an RTX A5000, both orders,
  with the same tokens with and without MTP drafts; Ternary Bonsai 2.5 27B went from 78.4 to
  79.0-79.1 on the A5000 and from 189.9-190.0 to 189.6 on the 5090, and Qwen3.6-35B-A3B's groupwise
  artifact ran 435.8-436.0 either way on the 5090. The attention layer's gate products that read
  the norm's `q8_1` take a branch the same way: it forks from the start of the query, key and value
  products and joins before the attention, which applies the gate, so they run beside the query
  and key norms and the rotation. Greedy decode of the 27B in IQ3_S went from 47.3-47.4 to
  47.5-47.7 tok/s on an RTX A5000 and from 108.7 to 108.9 on an RTX 5090, Ternary Bonsai 2.5 27B
  from 79.0-79.2 to 79.3-79.4 on the A5000 and from 185.2 to 186.5 on the 5090, with the same
  tokens; an RTX 4090 ran the 27B 70.0-70.2 either way, and Qwen3.6-35B-A3B's groupwise artifact
  ran 435.9-436.0 on the 5090. Qwen3.8-Flash-Next quantizes its GDN input
  inside the projection and keeps its order. `PTQ1_0` has kernels of its own: its bytes hold five
  values that lie 16 (or 8) apart, so a slice's eight words come from different bytes and digits in
  each slice. One column (up to eight before sm_80) takes the lane kernel
  (`src/ops/linear/gguf/ggml_bridge_ptq1.cuh`): a lane takes whole 128-value blocks and walks their
  digits in value order, two rows share each activation load, and 8 lanes take a pair of rows, 16 or
  32 when a product's row pairs would fill fewer than six warps an SM or a lane would walk more than
  12 blocks (the 27B's down product, 5120 rows over K = 17408, takes 35.8 µs at 16 lanes and 41.0 µs
  at 8 on an RTX 3090). It reads its `q8_1` activation transposed, in the order of PrismML's kernel:
  value `e` of a 128-value block lies in plane `e / 16`, so the lanes of a row pair read neighbouring
  16 bytes, and each 32-value slice keeps its scale beside its sum as an exact 16-bit integer. On
  sm_120 each slice loads its own scale and sum; older cards load a block's four at once. On sm_80 and
  newer, 2 to 20 columns take the integer tensor cores
  (`src/ops/linear/gguf/ggml_bridge_ptq1_tc.cuh`): a warp multiplies 16 or 32 rows (or 16 gate rows
  and their 16 up rows) by up to three 8-column tiles with `mma.m16n8k32.s8`, each lane reading three
  of a block's seven words and placing their values in the k slots it shares with the activation's
  bytes, and the eight warps of a block split the rows' blocks, their sums added in warp order. Each
  slice's dot is an exact integer in both kernels, and within a kernel a column's sum does not
  depend on the other columns; the two kernels add a row's blocks in different orders, so a
  verification call's sums may differ from a decode call's in their last bits.
  On sm_80 and newer, the device profile can select `gguf_vector/ptq1_0` for one to 20 columns. Its
  `staged` schedule copies single-column weights into shared memory with `cp.async`. Tensor
  cores use a register ring for one tile and shared memory for two or three. Both schedules
  keep the same reduction order. The RTX 3060 profile uses this schedule through 16 columns.
- **Routed experts of two to eight tokens.** A call of at most 128 pairs runs its down products, and
  its gate and up products but `Q8_0`'s (and `IQ4_NL`'s past four tokens), in one block a
  multiprocessor (`moe_shares_kernel`): the warps of the launch share the call's experts and rows
  evenly, and each decodes four rows of an expert once for all of its tokens. On sm_80 and newer,
  `NVFP4` rows reach the warp through shared memory: while a warp decodes four rows, `cp.async`
  copies its next four into a two-slot ring, 16 bytes a lane, where the format's 36-byte blocks
  leave the words of a lane unaligned for wide loads in place. Its down products of one token take
  this form too, where the ring fits the block's shared memory. Qwen4-35B-A3B's, Qwen3.8-Flash-Next's and, in calls of 2 to 8 tokens, Gemma 4
  26B-A4B's and Flint's device experts take grouped kernels that also quantize their middles once
  ([expert kernels by width](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#expert-kernels-by-width)). One token's other products
  keep a block per expert: even shares decoded Gemma 4 26B-A4B at 451.6 tok/s against 457.9 and
  Flint at 444.7 against 451.6 on an RTX 5090, and Gemma 4 26B-A4B at 207.7 against 210.1 on an RTX
  3090 with its rows through the ring. The sums keep their bits in every form. Inkling 2's down
  products on an RTX 3090 (December 12, 2026), µs, before and after the ring: 24.4 and 22.4 at one
  token, 34.5 and 31.2 at two, 50.2 and 46.5 at four; it decoded 118.2 tok/s and 119.4 without
  drafts, 169.3 and 170.2 with DSpark. `IQ4_NL`'s products at four tokens kept their time through
  the ring (48.8 and 48.9), so the other formats load in place. One layer's gate and up + down
  products on an A40 (300 W, December 8, 2026), µs, before and after the even shares:

  | Tokens | Inkling 2's widths, NVFP4 | DeepSeek-V4.1's widths, IQ1_M and IQ2_XXS |
  |---|---:|---:|
  | 2 | 96.1 + 57.8, 91.6 + 53.4 | 152.3 + 103.3, 150.5 + 88.6 |
  | 4 | 164.6 + 106.6, 160.2 + 90.8 | 371.7 + 251.0, 323.3 + 178.6 |
  | 8 | 342.9 + 254.3, 300.3 + 166.3 | 819.7 + 449.4, 458.0 + 272.0 |

  `IQ4_XS` gate and up products at Inkling 2's widths are slower at three and four tokens (131.3 to
  134.7 and 151.0 to 157.7) and faster at eight (246.4 to 240.8).
- **More columns** (prompts) take llama.cpp's integer tensor-core kernel (`mul_mat_q`, vendored
  in `third_party/ggml-quants` under its MIT license with the changes its `README.ninfer.md`
  lists) with its Ampere tile table; `PTQ1_0` takes it with a tile loader that expands each
  block to int8 values -1, 0 and 1 and reads the scale from its last word in the same pass.
  The four 32-value products share one scale on tensor cores. DP4A keeps four copies.
  Each product applies the weight scale before the activation scale. For `Q2_K`, `Q3_K`, `IQ1_S`,
  `IQ1_M`, `IQ2_*` and `IQ3_*` a block starts the loads of its next weights while it multiplies the
  current ones, at the tile widths and architectures where that measured faster, and looks up the
  codebooks of the `IQ` formats in shared memory. The sums keep their bits. An `IQ3_XXS` matrix of
  39,936 rows and 6,656 columns (Muse Glimmer's gate and up), µs without and with this form,
  December 22, 2026:

  | GPU | 16 tokens | 1,024 tokens |
  |---|---:|---:|
  | RTX 5090 | 133, 91 | 1,668, 1,455 |
  | RTX 4090 | 231, 180 | 2,323, 2,099 |
  | RTX 3090 | 304, 244 | 5,271, 4,920 |
  | RTX 2080 Ti | 563, 475 | 10,400, 9,400 |
  | Tesla V100 | 504, 450 | 15,214, 14,420 |
  | Tesla P40 | 1,110, 998 | — |

  Muse Glimmer IQ3_XXS with 15 DFlash2 drafts a round and `--no-draft-probes`, greedy, tok/s without
  and with it, the replies the same:

  | GPU | C++ queue | Recurrence | Story | 8,191-token summary | First token of it, s |
  |---|---:|---:|---:|---:|---:|
  | RTX 5090, 575 W | 225.5, 253.0 | 470.2, 528.1 | 111.6, 125.5 | 141.8, 157.5 | 1.98, 1.91 |
  | RTX 4090, 450 W | 176.8, 202.7 | 279.6, 321.1 | 78.3, 90.2 | 90.4, 102.5 | 2.47, 2.35 |
  | RTX 3090, 350 W | 100.0, 111.9 | 185.5, 207.5 | 46.6, 52.4 | 54.3, 59.6 | 6.00, 5.71 |

  Rounds of up to eight rows take the vector kernels and kept their speed.

  On the RTX 30 series and the other `sm_86` cards a dense product whose columns leave 1 to 64 past
  whole 128-column tiles computes the rest in a second launch with a narrower tile, where the matrix
  is large enough (24 million weights for up to 32 columns, 80 million above). Products of 39,936
  by 6,656 on an RTX 3090, December 23, 2026, µs without and with it:

  | Format | 129 columns | 160 columns | 192 columns |
  |---|---:|---:|---:|
  | `IQ3_XXS` | 1,148, 791 | 1,074, 905 | 1,084, 973 |
  | `IQ2_S` | 1,363, 946 | 1,365, 998 | 1,378, 1,114 |
  | `Q4_K` | 1,201, 869 | — | 1,206, 1,007 |

  Muse Glimmer IQ3_XXS there reached the first token of a 169-token prompt in 0.182 s instead of
  0.203; prompts of 225, 4,066 and 63,994 tokens kept their time within 2%. An RTX 4090 gained in few
  formats and lost up to 34% in `Q8_0`, so other architectures keep one launch. The sums may differ
  in their last bits from one launch's.

  `IQ1_M` has no such kernel for
  dense matrices, whose products of up to 64 columns take the vector kernel in groups of eight and
  wider ones dequantize to BF16 and run cuBLAS. A dense matrix of any format whose rows are no whole
  number of the kernel's 128-row tiles (Qwen4-35B-A3B's Gated DeltaNet a and b projections, 32
  rows) takes the same route. Routed experts in `IQ1_M`
  take that kernel with NInfer's tile loader for the format once a call routes more than 16 rows to
  each expert on average for gate and up products and 6 for down products, the vector kernel in
  groups of eight columns below that (`--iq1m-experts`,
  [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#iq1_m-experts-in-prompt-chunks)).
- **NVFP4 activations on Blackwell.** On a card that runs the 120a code (the RTX 50 series and the
  RTX PRO Blackwell cards), the matrix kernel of NVFP4 routed experts (Inkling 2's UD builds,
  Edge0's NVFP4 latent experts) takes NVFP4 activations and multiplies on the FP4 tensor cores
  (W4A4, the vendored kernel's `GGML_PREC_Q4` tiles) instead of taking `q8_1` on the integer ones;
  calls of up to eight tokens keep the vector kernels and `q8_1`. Each activation column takes the
  factor amax / 1536 of its largest magnitude, and each 16 values the E4M3 scale that maps their
  largest magnitude to 6 or the one that maps it to 4, whichever reconstructs them with the smaller
  sum of absolute errors: the rule of the NVFP4 checkpoints these experts come from (vLLM's
  `fouroversix_mae`). llama.cpp's rule (the factor amax / 2688; of the E4M3 code of the group's
  largest magnitude over 6 and the codes one and two steps from it, the one with the smallest
  squared error) gave Inkling 2 UD-IQ4_XS a perplexity of 6.487822 against this rule's 6.481974
  and `q8_1`'s 6.461859 over the first 40,960 bytes of WikiText's `00.txt` on an RTX 5090.
  `--nvfp4-w4a16` and `--nvfp4-w4a8-int` keep `q8_1`. On an RTX 5090 it prefilled a 12K-token
  prompt of Inkling 2 UD-IQ4_XS at 11.3k instead of 9.96-9.97k tokens/s
  ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#perplexity)).
- **NVFP4 device banks in decode calls.** A decode or verification call of up to eight tokens over
  device banks whose gate, up and down are NVFP4 (Qwen4-35B-A3B's
  [NVFP4 conversions](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint)) multiplies on the BF16
  tensor cores of sm_80 and newer cards (`src/ops/moe_experts/moe_experts_nvfp4_tc.cu`). An NVFP4
  weight, its E2M1 code times its block's E4M3 scale, is a BF16 value exactly, so the kernels form
  the stored weights as BF16 operands and multiply them by the BF16 inputs and middles as they
  are: no activation is quantized, and a row's sum is the tensor cores' FP32 sum of exact
  products. An expert's multipliers, SiLU and the per-pair rounding into the fixed-point sum are
  the integer kernels'. Each tensor-core operand pairs the two codes in one stored byte to keep
  the FP32 reduction order. The RTX 50 series converts each byte directly. On sm_80 through sm_89
  the kernels expand each byte to a BF16 pair with integer operations and multiply its block scale
  into both values. CPU threads do not reproduce these sums, so host and disk
  banks keep the vector kernels and `q8_1`, which `--nvfp4-w4a8-int` selects for device banks too.
  This form belongs to the Flash-Next expert kernels; Inkling 2's NVFP4 experts and Edge0's latent
  ones keep their vector kernels ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint)).
- **Routed experts in decode and verification calls of 9 to 64 columns** (DeepSeek-V4.1, and
  Gemma 4, Flint and Inkling 2 host or disk experts the device cache does not hold entirely, serving
  more than eight requests or verifying more than eight draft rows) take the vector kernel in groups
  of eight columns. Gemma 4, Flint and Inkling 2 take it whenever the CPU computes a share of the
  layer's misses (the default; `--expert-dma-share 1` turns the share off). DeepSeek-V4.1, and the
  others without that share, take it where it is no slower than the matrix kernel: a route table
  fitted on an RTX 3090 (`gguf::moe_vector_call_pays`) gives the vector kernel's time over the matrix
  kernel's for the format, the expert shape, the call's pairs and the layer's experts, and the call
  takes the vector kernels when the gate-and-up and down ratios weighted by their weights' bytes come
  to at most 1. Other cards take the RTX 3090's table. A host or disk call on the vector kernels
  leaves part of its misses to the CPU share, also one that routes to half the layer's experts or
  more (a round of many requests), and copies the rest into the layer's bank without bringing in the
  next layer's bank; a call on the matrix kernel copies every miss and, when it routes half the
  experts or more, then brings in the next layer's whole bank. Gemma 4, Flint and Inkling 2 device
  experts, and host or disk experts a cache holds entirely, take the matrix kernel past eight
  columns: on an A40 the vector kernels' rounds of 16 to 64 requests ran up to a quarter slower
  there end to end, against the table's operator times. Calls that take the vector kernels round
  differently from the device experts' matrix kernel; host and disk experts give the same bits.
  With a 4 GiB cache on an A40, 64 requests decode Gemma 4 26B at 528.9 tok/s, Flint at 238.6 and
  Inkling 2 at 211.5, against 167.8-181.5 and 79.4-81.5 on either kernel and 78.7 on the vector
  kernels before wide calls had the CPU share ([host experts at up to 64
  requests](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html#gemma-4-flint-and-inkling-2-with-host-experts-at-up-to-64-requests)).
- **Activations from their producers.** In a Qwen3.5-core call of up to eight columns, the kernel
  that produces a GGUF product's input (the RMSNorm, the fused Hadamard rotations of Bonsai's
  rotated rows, the SiLU and sigmoid gates, the GDN gating) writes its `q8_1` form, and the product
  reads it without a separate quantization launch. The kernels compute `d = amax / 127` and the
  codes `round(x / d)` without a division, by a correctly rounded reciprocal and one FMA
  correction, which gives the division's bits for every BF16 input (`ninfer_q8_1_value_test` checks
  every pair of BF16 values; magnitudes below 2^-112 keep the division). The RMSNorm of a 5,120-wide
  row splits its `q8_1` stores over five CTAs: on an RTX 5090 it takes 1.55 µs, against 1.04 µs
  plus 0.88 µs for the separate quantization. Single-request decode on an RTX 5090 went from 183.3
  to 189.0-189.1 tok/s for Ternary Bonsai 2.5 27B (`PTQ1_0`) and from 104.8-104.9 to 105.3-105.4
  for the GSQ-RCO IQ3_S Qwen3.8-27B, both orders of an A/B, with the same greedy tokens. The decode
  GDN input projection's parts reading the GDN gating's `q8_1` as well (a prompt call's did before)
  took them to 190.2 and 105.8 tok/s.
- **Token table** rows are dequantized exactly; a Bonsai table of `PTQ1_0` rows, stored rotated,
  is restored by its Hadamard signs as it is gathered.

The scales of `IQ2_XXS`, `IQ2_XS`, `IQ2_S` and `IQ3_XXS` are applied in FP32 where llama.cpp's
vector kernels round an integer rescale, and the vector kernels round each step of the formats the
CPU share also computes in a fixed order (`IQ1_M` with integer codes eight times its values), so a
decode step's logits can differ from llama.cpp's in the last bits; prompts use llama.cpp's own
arithmetic, and `IQ1_M` experts NInfer's tile loader.

## Serving

A converted artifact starts like any other; MTP, DFlash2 and Vision work as with the official
artifact. A Qwen3.8-27B GGUF with a [condensed vocabulary](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#a-condensed-vocabulary)
converts with zero rows up to whole 128-row tiles and drafts with MTP or context lookup only. The GSQ-RCO IQ3_S conversion is published as
[WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all):

```bash
./build/apps/ninfer-serve models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --model-id qwen3.8-27b --kv-dtype rk8v4 --gdn-state-fp16 --spec mtp --draft-tokens 3
```

## Measurements

GSQ-RCO IQ3_S (3.5 bits per weight, 10.95 GiB of weights) against the official Qwen3.8-27B NInfer
artifact (Q4/Q5 groups, 15.9 GiB of weights).

WikiText-2 test perplexity with the protocol of the GSQ-RCO model card (the test rows joined by
blank lines, disjoint 2,048-token windows, `ninfer-perplexity --disjoint`, BF16 KV):

| Artifact | Perplexity |
|---|---:|
| GSQ-RCO IQ3_S in NInfer | 7.071 |
| GSQ-RCO IQ3_S, model card | 7.07 |
| BF16 base model, model card | 7.05 |
| Official Qwen3.8-27B NInfer artifact | 7.286 |

The reasoning benchmarks of the [capability evaluation](https://iamwavecut.github.io/ninfer-all/eval/), with the protocol the
official artifact was scored with (EvalScope, temperature 1.0, one sampled run each, an RTX 5090):

| Benchmark | GSQ-RCO IQ3_S in NInfer | Official Qwen3.8-27B NInfer artifact |
|---|---:|---:|
| IFBench (prompt-level strict) | 80.33% | 77.67% |
| AIME 2025 | 100.00% | 96.67% |
| AIME 2026 | 100.00% | 96.67% |
| GPQA-Diamond | 88.38% | 87.37% |

The GSQ-RCO card reports 100 on AIME 2025 and 89.39 on GPQA-Diamond with its own protocol (BF16:
100 and 89.90). One run of GPQA-Diamond's 198 questions varies by about two points.

For GSQ-RCO IQ3_S, compare [eight GPUs with INT8 KV](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen38-27b)
or [draft settings on GeForce](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen38-iq3_s-draft-settings).
The [paired IQ3_S and official weights test](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#qwen38-27b-gsq-rco-iq3_s)
uses `rk8v4`, one request and the reference client.

The IQ3_S lead in plain decoding comes from reading 31% fewer weight bytes per token. Verification of several drafts gains
less than plain decode because the i-quants cost more arithmetic per byte than the official Q4/Q5
groups, and every extra column adds its own dot products; DFlash2's six-token verification is
where the two meet.

### PTQ1_0 matrix products

The tile loader reads the scale and expands the ternary digits in one pass. The table compares
the throughput of the dense matrix kernel with the two-pass loader in `98f99ac00`. Each result
uses the timings of the tile loop that the card's
[profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) selects.

The five matrices have 5120×17408, 10240×5120, 6144×5120, 5120×6144 and 34816×5120 weights
(rows × inputs) with 24, 32, 64, 256 and 512 columns each. The last matrix holds both gate and up
weights. The measurements start with packed weights and quantized activations and end with FP32
products, before the gate activation. Each run takes the median of 19 CUDA event times after
writing 192 MiB before each product. The ratio uses the sum of the two times per version in
A, B, B, A order. Each card ran Linux and CUDA 12.9, except the RTX 5090 with CUDA 13.1.
All output checksums matched on each card. These figures apply to the kernel alone.

| GPU | Limit | Median change | Range | Slower out of 25 |
|---|---:|---:|---:|---:|
| Tesla P100 SXM2 | 300 W | +5.24% | +4.47% to +38.69% | 0 |
| Tesla P40 | 250 W | +5.13% | −2.33% to +16.91% | 1 |
| Tesla V100 SXM2 | 300 W | +1.09% | −0.85% to +9.49% | 4 |
| RTX 2080 Ti | 260 W | +16.60% | +3.31% to +53.02% | 0 |
| A100 PCIe 40 GB | 350 W | +5.32% | +3.30% to +20.45% | 0 |
| RTX 3060 | 170 W | +2.94% | −0.53% to +13.96% | 8 |
| RTX 5090 | 600 W | +14.25% | +4.60% to +36.85% | 0 |
