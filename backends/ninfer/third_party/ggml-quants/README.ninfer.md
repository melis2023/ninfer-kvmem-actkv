# NInfer ggml block-quant sources

These files are copied from [llama.cpp](https://github.com/ggml-org/llama.cpp),
commit [`a25c9865fe03c954c93fd755b5d79ae86ba99750`](https://github.com/ggml-org/llama.cpp/commit/a25c9865fe03c954c93fd755b5d79ae86ba99750),
`ggml/include/` and `ggml/src/`, under the MIT license; see [LICENSE](LICENSE). Changes are
marked `NInfer:` in the source. Q4_0's DP4A matrix product (`mmq-vec-dot.cuh`, the route of GPUs
without integer tensor cores such as Tesla V100) takes its -8 offset term from the quantized
activation instead of the block's FP16 sum, which overflows once 32 activations sum past 65504.
IQ1_M, which llama.cpp multiplies on its vector kernels only, has a matrix tile loader
(`mmq-load-tiles.cuh`) and Ampere and Pascal config entries copied from IQ2_S's: each row of eight
grid values g with its ±1/8 shift becomes the int8 values 8g ± 1, each 16 values' scale
d(2s + 1)/8, as in NInfer's own vector kernel. NInfer runs it for routed experts only.
PrismML's PTQ1_0 (GGML type 143: 128 ternary values in 28 bytes, five base-3 digits a byte and one
binary16 scale; [ggml-org/llama.cpp#29672](https://github.com/ggml-org/llama.cpp/pull/29672) and
[#29676](https://github.com/ggml-org/llama.cpp/pull/29676), both open) has its block struct in
`ggml-common.h`, a matrix tile loader (`mmq-load-tiles.cuh`) that expands the digits to int8 values
-1, 0 and 1 and reads the scale in the same pass, and Ampere and Pascal config entries copied
from Q2_0's. The MMA product reads one scale per block. DP4A keeps one copy per 32 values.
Both apply the scale to each 32-value dot before the activation scale. NInfer runs PTQ1_0 for
dense products only. Up to 20 tokens on Ampere and newer (eight on older GPUs) use NInfer's own
PTQ1_0 kernel (`src/ops/linear/gguf/ggml_bridge_ptq1.cuh`).

NInfer compiles ggml's integer tensor-core matrix multiplication (`ggml-cuda/mmq.cuh`) and its
dequantizers through the bridge in `src/ops/linear/gguf/`, as a separate archive, and keeps only the
headers that code includes. Products of up to eight tokens use NInfer's own kernel
(`ggml_bridge_vec.cuh`), which reads the grids and block structs from `ggml-common.h`.
The products of a partial column tile stop at its last column (`j_max` of the `vec_dot` functions)
where `mul_mat_q_process_tile` is built with `partial_tiles`: NInfer's routed-expert kernel, whose
experts rarely fill their last tile (except 16-column tiles of IQ1_M, IQ3_S, IQ3_XXS and Q6_K). The dense
products keep the full tile, which the test would slow.

The flash-attention kernel (`ggml-cuda/fattn-mma-f16.cuh` with `fattn-common.cuh` and
`cp-async.cuh`, same base commit) runs Gemma 4's prompt attention (head widths 256 and 512)
through `src/ops/linear/gguf/ggml_fattn.cu`, which launches it without ggml's backend context.
The combine-loop barrier in `fattn-mma-f16.cuh` includes the exact condition from upstream
[`1bb2b9fcbe85c35c4e3b787e1c868ef05ca702f3`](https://github.com/ggml-org/llama.cpp/commit/1bb2b9fcbe85c35c4e3b787e1c868ef05ca702f3)
(PR #30103). It synchronizes before reusing the shared combine tile when
`nbatch_combine != DKQ/2`, including the Turing 512-wide 16/32-column configurations.
Outside the sparse form, the kernel's `KV_max` argument holds a window per query tile,
`{first key block, block count}` (`FlashAttentionArgs::windows`, derived from the mask by
`flash_attention_windows`): the tile runs that many key blocks from the first one, past the last
block from block 0 again, so a sliding window's staging ring skips the blocks no row of the tile
sees even where the window wraps around the ring. `flash_attn_ext_f16_process_tile` maps its block
counter through the shift and `flash_attn_ext_f16_iter` takes the next block's index for the
multi-stage preload. The bridge also passes the range of initialized slots for the whole prompt
piece. The tile loaders zero the other rows in shared memory, including the partial key blocks
at either end of a wrapped window. An additive mask alone cannot exclude a stale NaN from a
matrix product.

The local MMQ writeback supports BF16 Store and Accumulate. Split stream-K tiles retain FP32
partials and the existing summation order, adding the residual before one final BF16 rounding.

The tile loop has an asynchronous form at each column tile the bridge launches (J = 16, 32, 64 and
128; `mul_mat_q_process_tile` with `async_tiles`, `ggml_cuda_mmq_async_tiles_supported`,
`mmq_get_nbytes_shared` with its extra argument): the next activation tile and the raw weight tile
are staged through `cp.async` while the current one is multiplied, the weights unpack from shared
memory, and the loop takes three barriers an iteration instead of four. The values are unchanged. It
covers the formats whose 256-value step is a whole number of 8-byte words
(`ggml_cuda_mmq_async_row_bytes`): Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K and NVFP4 copy 16 bytes at a time,
Q2_0, PTQ1_0, IQ4_XS and IQ1_M 8 bytes at a time (`cp_async_ca_8`, added to `cp-async.cuh` with a `#pragma
once` so the kernel header can include it). Rows that start on 4 bytes only, whose value count is
not a whole number of 256-value steps (Gemma 4's 704- and 2112-wide rows in the 32-value formats),
copy 4 bytes at a time (`cp_async_ca_4`); the copy width is the kernel's `async_tiles` argument, 0
for the synchronous loop. Q6_K (210-byte blocks), Q3_K, Q2_K, IQ1_S, IQ2_*, IQ3_* and Q1_0 steps
start on 2- or 4-byte boundaries and keep the synchronous loop. The form needs `cp.async` (sm_80 and
later builds), the format's step bytes of shared memory per row on top of the loop's own (Q4_K takes
92.5 KiB at J = 128; Q8_0 fits the 99 KiB of an RTX 3090 only at J = 64 and narrower), and a row
count that is a whole number of row tiles, since the copy has no row clamp. The bridge selects it
per format through the `gguf_matrix/<format>` and `gguf_moe_matrix/<format>` device routes.

The synchronous loop has a form for the grid and K formats that starts each step's weight loads into
registers while the previous step multiplies (`ggml_cuda_mmq_fetch`, `ggml_cuda_mmq_take` and
`ggml_cuda_mmq_read_tiles` in `mmq-load-tiles.cuh`): the loaders take a reader as their first argument, and
one pass of the same code issues the loads while a second unpacks them. `ggml_cuda_mmq_reads_ahead` chooses
it by format, column tile and architecture. The codebooks of IQ1_*, IQ2_* and IQ3_* are copied to shared
memory once a block (`ggml_cuda_mmq_fill_grid`, `ggml_cuda_mmq_grid_bytes`), and stay in global memory where
the copy does not fit or measured slower: in 128-column tiles on Turing for the codebooks past 2 KiB, in routed
experts on Pascal, and in routed experts' tiles of up to 32 columns for the codebooks past 2 KiB on Volta, Ampere
and Ada, and for IQ1_M's on Blackwell. The loaders negate
bytes and test bits with integer arithmetic (`ggml_cuda_mmq_negate`, `ggml_cuda_mmq_ksigns`,
`ggml_cuda_mmq_sub4`) in place of the SIMD video instructions that GPUs after Kepler emulate. The values are
unchanged.
