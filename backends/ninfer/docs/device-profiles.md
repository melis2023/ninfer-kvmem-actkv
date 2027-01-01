# Device route profiles

Many NInfer operations have several interchangeable schedules: CTA shapes and warp counts of the
small-T attention kernel, the column tiles of the ternary and groupwise projections, whether the
probability-times-value product accumulates in FP16, which prompt-attention kernel prefills. The
compiled tables that choose between them were measured on one card. The best choice depends on the
part: its SM count sets how many CTAs fill a wave, its memory system sets where a kernel stops being
latency-bound, and a schedule that is best on an RTX 5090 can be several times slower on an RTX 3090.

A device route profile records, for one GPU model, the schedule each operation takes per width band
as a measurement found it. The engine installs it before any operation runs; operations without an
entry keep their compiled route.

## Where profiles come from

Up to three layers answer, per route key:

1. **Your profile file.** `$NINFER_DEVICE_PROFILES`, else `$XDG_CACHE_HOME/ninfer/device-profiles.json`,
   else `~/.cache/ninfer/device-profiles.json` (`%LOCALAPPDATA%\ninfer\device-profiles.json` on
   Windows). `--device-profile-path` names another file.
2. **The built-in table.** Profiles measured on 70 GPU models ship inside the binary
   (`src/runtime/engine/device_profiles.json`); the Profile column of the [card
   tables](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) shows which. Each desktop, workstation and data-center entry was measured
   at the card's default power limit. Two Pascal entries (GTX 1080 Ti at 250 W and Tesla P40 at
   250 W, 55 routed keys each) were measured on December 8, 2026 by a `61` build on CUDA 12.8.
   48 entries were measured on November 23, 2026 by the release
   image of master 5342f9f, whose one executable serves every card (`cuda13.4` with
   `75;80;86;89;120a`; `cuda12.9` with `70` for the Tesla V100-SXM2-32GB), with that build's route
   catalog. 11 were measured on November 24, 2026 the same way by the release image of master
   6e1937e (`cuda12.9` for the Tesla V100s): the RTX 4070, 4070 Ti, 4070 Ti Super and 4080, RTX 3090
   Ti, RTX A2000 12GB, RTX 2070, 2070 Super and TITAN RTX, Tesla V100-SXM2-16GB and V100-FHHL-16GB.
   The RTX 4080 Laptop GPU's entry is a full calibration by release 2026-12-06.7 (its CUDA 12.8
   backend) on one laptop on December 9, 2026, whose power limit is not recorded. The RTX 5090 D's is one
   by a CUDA 13.4 build at 575 W on December 16, 2026. The other 7 keep
   the measurements of earlier builds, because Vast.ai and RunPod had none of these cards at its
   default power limit on either day, or the rented host did not start: the RTX 5090 D v2, RTX PRO
   4500 Blackwell Server Edition, RTX 3050, RTX A4500, RTX 2060, Tesla T4 and Tesla
   V100-PCIE-32GB. The ternary small-T bands past 32 columns
   (`t2_i8_small/*`) of 54 entries were measured again on November 28, 2026, at each card's default
   power limit, by the release image of master d1d25da, whose catalog has the 40-, 48- and 56-column
   schedules; the RTX 3090's were chosen by whole-model decode the same day. The four Tesla V100
   entries have no such keys. Vast.ai had none of the RTX 5090 D v2, RTX PRO 4500 Blackwell Server
   Edition, A10, A100 80GB PCIe, RTX A4500, Quadro RTX 4000 or Tesla T4 at its default power limit
   that day; their entries keep the compiled route past 32 columns.
   The hyper-connection reads (`hyper_connection/*`) of eight Blackwell entries were measured on
   December 7, 2026, at each card's default power limit, by a `120a` build of the change that added
   them: the RTX 5060, 5060 Ti, 5070, 5070 Ti, 5080 and 5090 and the RTX PRO 4000 and 5000. These
   entries also took the other keys they lacked from that run and kept the bands they had.
   The RTX PRO 5000 entry adds nine GGUF projections, two BF16 routers and the Q6 head
   with 2,048 inputs, measured on December 14, 2026 at 300 W with CUDA 13.4. It keeps
   the 169 earlier keys and their bands. The [six RTX cards in the GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#hardware)
   have grouped Q5_K column measurements (`gguf_grouped_columns/q5_k`) at their default power limits with CUDA 13.4.
   The RTX 3090 Ti and RTX PRO 6000 Blackwell Server Edition also have measurements for the nine GGUF projections,
   two BF16 routers, Q6 head with 2,048 inputs, PTQ1_0 matrix tiles and BF16 and MXFP8 expert rows.
   The Server Edition adds six hyper-connection reads. A measured entry keeps the built-in bands of the keys
   calibration does not measure (below), and the
   RTX 3090 entry keeps the `gguf_vector/q4_k` and `gguf_vector/q6_k` bands chosen by whole-model
   decode. Variants that report different names have their own entries, such as the PRO 6000's Workstation (600 W),
   Max-Q (300 W) and Server editions. The Turing entries come from the `75` code, the only code that
   runs on them; its route catalog lacks the keys a Turing build never selects.
3. **The compiled route** of each operation, for a key neither names.

Calibration uses the built-in schedule for the current GPU, operation and width as its reference.
If the table has no applicable choice, the reference is the operation's compiled route.
A local override must beat that reference in both confirmation passes. The compiled route
can compete against a named built-in choice. An empty schedule records its win.

A tie leaves no local override. A new measurement also retires an earlier local choice for the
same widths in a compatible environment. Other widths and keys keep their previous choices.
A gap between two local overrides uses `builtin` to follow the current built-in schedule.
If no candidate wins on a fresh setup, the utility creates no profile entry.
An automatic startup check can test a width again when the cache has no override for it.

A GPU with neither a file entry nor a built-in one is calibrated once when the engine starts, before
the weights are loaded. For the built-in table this took 88 to 288 seconds on Ampere, Ada and
Blackwell cards with 46 or more SMs, 223 to 375 seconds on smaller ones, 171 to 336 seconds on
Turing cards and 12 seconds on the Tesla V100, and the result is written
to the profile file for later starts. A `70` build runs its own native projection and attention
routes, which no profile key steers, so it calibrates the two-stage GDN switch and the GGUF vector
and MoE load schedules alone.

An entry applies only to the same hardware class (the GPU name and compute capability) and the same
SM count, so a laptop part that shares a desktop part's name but not its SM count is calibrated on its
own. With several GPUs (`--devices`), every distinct device gets its own profile.

`--device-profile auto` (the default) follows the order above, `--device-profile calibrate` measures
again and stores the result over the file's entry, and `--device-profile off` uses the compiled
tables only.

## Stale and outdated profiles

Each calibrated entry records its provenance in a `calibration` block:

```json
{"hardware_class": "nvidia-geforce-rtx-3090-sm86", "multiprocessors": 82, "origin": "ninfer-calibrate on NVIDIA GeForce RTX 3090",
 "calibration": {"route_catalog": "33f546be871d5bec", "ninfer_build": "v0.12.0-41-gabcdef0",
                 "cuda_driver": 12080, "cuda_runtime": 12080, "date": "2026-10-02T09:30:00Z"},
 "routes": {"...": [[32, "r16c8"]]}}
```

`route_catalog` is a digest of every route key calibration measures and of the candidate schedules
it times for each (`src/calibration/route_catalog.cpp`). When a new build adds, renames or drops a
key or a schedule, its digest changes, and an entry of the profile file measured against another
digest is not applied: the engine logs a warning naming both digests and the build that measured
the entry, and the built-in profile (or, for a GPU without one, a fresh calibration at start)
takes its place. `--device-profile calibrate` or `ninfer-calibrate` measures it again. An entry in
the file without a `calibration` block is ignored the same way. The built-in table is compiled with
the binary and is not checked. A Blackwell card running Ampere code skips the Q8_0 vector
probe and excludes it from the digest, just as in a native Blackwell build.

The file's format is `ninfer.device-route-profiles` with `schema_version` 2. A file of another
version is not read: the engine logs that it was written by another build and asks for a
recalibration, which replaces a file of an older version as a whole (its entries are unusable by
this build). A file of a newer version is left untouched.

## Calibrating by hand

```bash
ninfer-calibrate --print > my-gpu.json
```

`ninfer-calibrate` measures every route family on the current GPU (`--device N`) and stores the profile
where the engine looks for it (`--out PATH` elsewhere); `--print` writes the stored entry, with its
`calibration` block, to stdout. `--detail` logs every candidate's time, `--only PREFIX` limits the
run to route keys with that prefix, and `--no-ternary`, `--no-groupwise`, `--no-attention` and
`--no-linear-attention` skip whole families. A limited run replaces only the keys it measured: the
stored entry keeps the others when it was measured against the same route catalog, and is replaced
whole otherwise. Close other GPU work first: the measurement assumes an idle device.

Each candidate is timed through the same dispatch an inference call uses, on synthetic weights and
caches of the registered model shapes, with the L2 cache flushed before every sample, as the median
of eleven runs. A candidate replaces the compiled route only when it is at least 3 % faster, the win
survives a second interleaved measurement, and its output matches the compiled route's to within
5 %.

## What is calibrated

| route key | chooses | measured on |
|---|---|---|
| `t2_i8_route` | small-T kernel or prefill GEMM per width, ternary (Bonsai) projections | the GDN layer's projections at widths 16 to 192 |
| `t2_i8_small/<N>x<K>` | row and column tile of the ternary small-T kernel; past 32 columns a single launch of 40, 48, 56 or 64 columns (`r32c40`, `r32c48`, `r32c56`, `r32c64`, `r32c64w1`, `r16c64w1`) instead of the compiled launches of 32 columns and the rest | every ternary projection shape, widths 1 to 32, 40, 48, 56 and 64 |
| `q4_q5_attn_input/...`, `q4_q5_gdn_input/...`, `q5_linear_add/...`, `q4_linear_swiglu/...` | fused groupwise (Qwen3.6/3.8) projection schedules | the model shapes, widths 1 to 64 |
| `attn_i8_small/h24/<kv>/w<W>` | warps, CTAs per SM, key block, split QK (`q`) and early fetch (`e`) of the INT8-family small-T attention; for `int8` also `8x2x32p`, the pipelined kernel that keeps V codes INT8 in shared memory and streams the next 32-key tile through two stages | query widths 1 to 8, KV windows 8K, 64K and 262K, for `int8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`; 16 query heads over 2 KV heads (Qwen3.6-35B-A3B) run the compiled rule: the RTX 3090's tiers for the nearest query row counts changed a verification round of three MTP drafts by +0.4 % after a short prompt and -1.2 % after 45,000 tokens |
| `attn_pv_f16` | FP16 accumulation of the probability-times-value product per key tile | a 1024-token prompt chunk at 32K and a decode step at 131K |
| `attn_pack_gqa` | the standard INT8 prompt kernel with each KV head's query heads packed into its tiles (PackGQA) | a 1024-token prompt chunk at 32K and 131K |
| `attn_prompt_fast` | the fast prompt-attention kernel (rows kept in registers, FP16 PV per tile) | a wave-aligned prompt chunk at 32K and 131K |
| `attn_prompt_split` | whether the fast prompt kernels (the INT8 family and the row-scaled FP8 cache) may split a launch's keys over several CTAs per row block and merge their partial rows (`off`), for calls of more than 64 columns whose row blocks alone would leave SMs idle; the split count comes from a cost model over the SM count | a 256-token continuation at 32K and 131K and a wave-aligned chunk at 131K, where the fast kernel serves prompts |
| `attn_parallel_tiles` | single-row chunked small-T attention over an INT8-family cache as parallel query tiles (one batched append, one split-KV launch over every tile, one reduce) instead of serial fused chunks; widths without an exact 2-8 column tile divisor stay serial; `NINFER_ATTN_PARALLEL_TILES=0\|1` overrides | 16 and 32 verify columns at 32K and 131K |
| `q4_linear_add/5120x<k>` | the small-T Q4 residual projections (`small_t_c8`, `small_t_c16`, `small_t_c32`) for the attention or GDN output (k = 6144) and the MLP down (k = 17408) of a Q4-output artifact | widths 1 to 32 |
| `gguf_shared_middle/q8_0/2048` | `prepared` quantizes a 512-wide shared expert's BF16 SwiGLU output for its Q8_0 down rows | two to eight columns on RTX 3090 and 4090, measured with [Qwen4-35B-A3B DFlash2](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) |
| `gguf_vector/ptq1_0` | dense PTQ1_0 products on cards with tensor cores of `sm_80` or newer. `staged` selects the single-column shared-memory kernel and the staged tensor-core schedules for 2–20 columns | each width on the 17,408x5,120 and 5,120x17,408 projections together and on the fused gate and up projection separately; both must win and match the BF16 output exactly |
| `gguf_vector/q8_0` | Single unfused Q8_0 projections with 1–8 columns below `sm_90`. `w1` uses one warp per block. `aligned_w1` also uses aligned word loads when the weight address and row stride are multiples of two bytes. Shape-specific schedules take precedence. Missing or empty bands keep four warps. Devices with `sm_90` or higher skip this key even in compatibility builds. | Calibration times 1792×5120, 4608×5120, 5120×8192, 14336×5120, 12288×2048 and 129280×4096 together. A candidate must beat the configured margin (default 3%), match FP32 bits and win the interleaved per-shape sum by half the margin without losing more than 3% on any shape. |
| `gguf_vector_fused/q8_0` | Single fused `[gate; up]` Q8_0 SwiGLU/GeGLU projections with 1–8 columns below `sm_90`. `w1` uses one warp per block; `aligned_w1` also uses aligned word loads when the weight address and row stride are multiples of two bytes. Missing or empty bands keep four warps. Devices with `sm_90` or higher skip this key even in compatibility builds. | Calibration times 6144×2048, 11008×4096, 14336×5120 and 17408×5120 fused SwiGLU projections together. A candidate must beat the configured margin (default 3%), match BF16 output bits and win the interleaved per-shape sum by half the margin without losing more than 3% on any shape. The RTX 3060 (170 W) uses `aligned_w1` at 1–5 columns and `w1` at 6–8. |
| `gguf_vector/q4_k`, `gguf_vector/q6_k` | scalar or cooperative vector loads in the public GGUF Linear Op and SwiGLU, measured on both 17,408x5,120 and 5,120x17,408 plain projections and the 34,816x5,120 gate/up projection | widths 1 to 8; calibration requires both plain and fused sweeps to win. The RTX 3090 profile takes cooperative Q6_K at widths 1 to 8, and Q4_K at width 1, where the fused form alone does not win but whole-model decode does |
| `gguf_vector/q5_k` | scalar or cooperative vector loads (8-lane `qh` and pair `ql` warp-shuffle sharing) in unfused GGUF `Q5_K` Linear projections, measured on 17,408×5,120 and 5,120×17,408 plain projections | widths 1 to 8; calibration requires bit-exact BF16 output and the configured margin. The RTX 3060 (170 W) takes `cooperative` at widths 2 to 8 |
| `gguf_projection/<format>/<rows>x<k>` | `static_k` specializes the row width. For Q8_0, `aligned_r2` and `aligned_r4` read packed weight bytes in groups of two or four output rows per warp. All three use the vector projection's integer products, scales and reduction order. | Three to eight columns. The RTX 3090, 4090, 5090, RTX PRO 5000 Blackwell, A40, GTX 1080 Ti and Tesla P40 entries cover the Q5_K 12,288 × 2,048 projection and eight Q8_0 target and DFlash2 projections. |
| `gguf_matrix/<format>` for `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_nl`, `q4_k`, `q5_k`, `q2_0`, `iq4_xs`, `nvfp4`, `ptq1_0` | `async`: the format's integer matrix kernel staging both tiles through `cp.async` at each column tile (16, 32, 64 and 128 columns) (three barriers an iteration instead of four) against the compiled loop, over the 17,408x5,120 and 5,120x17,408 projections in BF16. The formats whose 256-value step is a whole number of 16-byte words copy 16 bytes at a time, Q2_0, IQ4_XS and PTQ1_0 8 bytes; rows whose bytes or start are multiples of 4 bytes only (the 704- and 2,112-wide rows of the 32-value formats) copy 4 bytes. Listed on sm_80, 86, 89 and 120a builds; taken only where the row count is a whole number of 128-row tiles, the row bytes and the weight pointer are multiples of 4 bytes and the shared memory fits (Q4_K takes 92.5 KiB at 128 columns; Q8_0 fits an RTX 3090's 99 KiB only at 64 columns and narrower). The values are those of the compiled loop | widths 9 to 4,096 (9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512, 768, 1,024, 1,280, 1,536, 2,048, 3,072, 4,096); calibration keeps `async` on a 3% win that holds at 1.5% on a recheck. Past the last band the compiled route runs. Of the 53 built-in sm_80 and newer classes, the 51 whose entries measured these keys all take `async` at some width for Q4_0, Q5_0, Q4_K, Q5_K, IQ4_NL and Q2_0, 20 for Q8_0 and 20 for IQ4_XS; the RTX 5090 D v2 and RTX PRO 4500 Blackwell Server Edition entries predate them. NVFP4 is measured on 49 classes, which all take it at some width and 21 at every width. The matrix kernel takes dense PTQ1_0 products past 20 columns on these cards. The RTX 3090 takes asynchronous PTQ1_0 tiles at 18 to 32 columns and from 66 on. The other cards follow the [built-in table](https://github.com/iamwavecut/ninfer-all/blob/master/src/runtime/engine/device_profiles.json) |
| `gguf_moe_matrix/<format>` for the same formats and `iq1_m` | the same staging in the routed MoE matrix kernel, over 64 experts of 640x2,560 rows at 8 to 1,024 pairs per expert (8, 16, 17, 32, 33, 48, 64, 65, 128, 256, 512, 1,024; the pairs divided by the expert count set the tile: the narrowest of 16, 32, 64 and 128 columns that holds one and a half times as many; in the compiled loop on Ampere and Ada cards, for every format but Q2_K, and with FP4 activations, 32 columns up to 64 pairs and 128 above). Q8_0's staging buffers fit 64 columns at most, so its band at 64 pairs decides for more pairs too; IQ1_M, which has no dense matrix kernel, copies 8 bytes at a time. Taken only for banks whose expert pointers are 16-byte aligned (`MoeTable::aligned16`, which Gemma 4, Flint, Qwen3.8-Flash-Next and Edge0 set for their device banks and for the banks, slots and slot pools that bring host or disk experts to the device, and DeepSeek-V4.1 for the banks and slots that bring its host or disk experts); the row stride sets the copy as in the dense kernel | pairs per expert, 8 to 1,024. The 51 sm_80 and newer classes whose entries measured these keys take `async` at some pair count for every listed format, at every pair count for Q4_0, Q5_0, Q4_K, Q5_K, IQ4_NL, Q2_0 and IQ4_XS (48 for IQ1_M, 5 for Q8_0); NVFP4 is measured on 49 of them, which all take it and 43 at every pair count |
| `gguf_moe_vector/q4_k`, `gguf_moe_vector/q6_k`, `gguf_moe_up/q4_k`, `gguf_moe_up/q6_k` | scalar or cooperative GGUF MoE vector loads, measured with three experts and reordered slots; generic products test separate plain and fused SwiGLU forms on 640x2,560 rows at chunks 1, 2, 4, 8, and decode-up uses 640x2,560 rows at chunks 1, 2, 4 | per-type, per-chunk calibration; the RTX 3090 profile takes cooperative Q6_K products at chunks 1 to 4 and Q6_K decode-up at chunk 4 |
| `gguf_grouped_columns/q5_k` | `four` and `eight` reuse a decoded Q5_K slice across four or eight columns of a dense group, with four rows per warp. DeepSeek-V4.1 uses this for its grouped attention output projection. A single token, a missing or empty schedule, or a shape outside the kernel's domain (packed Q5_K rows, full tiles of 4 rows for `four` or 16 for `eight`, 32-bit offsets) keeps the original routed vector product and its own column schedule. Sparse MoE never reads this key. | Each width from 2 to 8 tokens, all tokens in every one of eight groups of 1,024 rows by 4,096 values. Each sample cycles four times over six distinct weight sets after the L2 flush. The FP32 outputs must match the fallback bit for bit. |
| `gguf_moe_columns/<format>/spread`, `gguf_moe_columns/<format>/whole` for `q8_0`, `q4_0`, `q5_0`, `q1_0`, `q4_1`, `q5_1`, `q2_0`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `iq4_nl`, `iq4_xs`, `mxfp4`, `nvfp4` | `one`: a MoE vector product of a decode or verification call of 2, 4 or 8 tokens runs its tokens one column a pass instead of all of them at once, which computes the same bits. `spread` keys serve rows whose K leaves 32-value slices past whole warps (Inkling 2's 2,304 and 1,280; Q2_K and IQ2_XS have no such form), `whole` keys the others. Both a [gate; up] product with its down product (Inkling 2, Edge0) and a fused SwiGLU or GeGLU pair with its down product (Gemma 4, Flint, DeepSeek-V4.1, Qwen3.8-Flash-Next) must run faster | 48 experts, every token routing 8 and a call of 8 tokens routing 32 of them once and 16 twice, at 2,304x1,280 (`spread`) and 2,048x1,024 (`whole`), chunks 2, 4 and 8. 62 entries carry these keys: 59 measured at each card's default power limit by the release image of master 6e1937e on November 24, 2026 (the RTX 5090 by #453's build earlier that day, the RTX PRO 5000 Blackwell on December 7), the GTX 1080 Ti and Tesla P40 on December 8 and the RTX 4080 Laptop GPU on December 9. Of the 38 keys an entry takes `one` at some chunk for 38 on the sm_80 cards (33 to 36 at every chunk), 37 on the Tesla V100s (32 to 34), 35 to 37 on Blackwell (15 to 28), 30 to 36 on sm_86 (13 to 30), 26 to 36 on Turing (13 to 21), 13 to 32 on Ada (0 to 13: the L4 13, the L40 and L40S 15, the RTX 4090 and RTX 4080 Laptop GPU 23) and 4 on Pascal (2); a second RTX 5090 chose the same bands for 33 keys, the other five differing at 2 or 4 tokens. All 60 entries from sm_70 on take `one` at some chunk for 12 keys, every IQ1_S and IQ1_M form among them, and the two Pascal entries for none of those; 8 do for Q8_0's `spread` key (the Pascal entries among them) and 20 for its `whole` key. The RTX 3090's NVFP4, IQ4_XS, Q4_K, Q5_K and IQ4_NL `spread` keys run the requested chunk against its calibration: Inkling 2's UD-IQ4_XS decoded with DSpark after a 32,070-token prompt at 114.7 tok/s with the calibrated bands and 119.8 without any columns key on each of two RTX 3090s at 350 W (four alternating runs each, every run slower with the bands), and at 119.0 with only the NVFP4 key at the requested chunk. The other 7 classes run the requested chunk: the RTX 5090 D v2, RTX 5880 Ada, RTX 3050, RTX A4500, RTX 2060, Tesla T4 and Tesla V100-PCIE-32GB |
| `moe_dense_rows/bf16`, `moe_dense_rows/mxfp8` | the routed experts over BF16 or MXFP8 rows (Inkling 2's UD-Q8_K_XL banks) on CUDA cores (`simt`) or tensor cores (`mma`: BF16 m16n8k16 products, each 32 columns' sum taken alone, MXFP8 codes entering as their values times 2^-8). Listed on sm_80, 86, 89 and 120a builds; where no band reaches a call's width, calls of 1,024 pairs or more take `mma` | an Inkling 2 layer's [gate; up] (2,304x2,304) and down (2,304x1,152) products over 128 experts, eight per token, at 64 to 16,384 pairs a call (64, 128, 256, 512, 1,024, 2,048, 4,096, 16,384). Measured on eight Blackwell classes and the RTX 3090, RTX 4090 and A40 on December 7, 2026 and on the RTX 4080 Laptop GPU on December 9: BF16 rows take `simt` at 1,024 pairs on the RTX 5060, 5060 Ti, 5070 Ti and 5080, at 1,024 and 2,048 on the RTX 4090 and RTX 4080 Laptop GPU, and `mma` at 512 on the RTX 5090; MXFP8 rows `simt` at 1,024 pairs on the RTX 5060 Ti, 5080 and RTX 4080 Laptop GPU and at 1,024 and 2,048 on the RTX 4090 |
| `hyper_connection/q8_0/<hidden>`, `hyper_connection/bf16/<hidden>` for 2,048, 2,560 and 5,120 | `narrow`: a Qwen4 or Qwen3.8-Flash-Next hyper-connection read of up to eight tokens with one matrix format runs the three launches older cards run instead of the pair of thread-block cluster launches. Listed on sm_80, 86, 89 and 120a builds; only sm_90 and newer cards have the pair, so calibration measures these keys on them alone. The two schedules sum in different orders. For Qwen4 and Flash-Next, target decode and verification calls of up to eight columns use the schedule at width one, including each group in exact wide lookup verification. Prompt and draft calls use the measured width | the fused write and read at widths 1 to 8, replayed from a CUDA Graph with the Engine's early kernel starts: with the weights in the L2 cache, as the weight read-ahead leaves them, and from DRAM; `narrow` must win both. Of the eight measured classes none takes it for BF16 matrices. For Q8_0 at hidden 2,048 (Qwen4-35B-A3B) the RTX 5070 takes it up to 4 tokens, the RTX 5060 up to 3, the RTX 5060 Ti at 1, 3 and 4, the RTX 5080 and RTX PRO 5000 at 1, and the RTX 5070 Ti, RTX PRO 4000 and RTX 5090 never; at 2,560 all eight take it at some width (the RTX 5090 at 1 only), at 5,120 all but the RTX 5090. Qwen4-35B-A3B GSQ-RCO IQ3_S with host experts on an RTX 5070 (PCIe 3.0, a Xeon W-2133), one prompt with the same text: 128.2 tok/s without drafts with the pair and 131.0 with the calibrated bands (means of two servers), MTP 243.9 and 247.9, DFlash2 260.5 and 261.3 |
| `moe_route/bf16/2048`, `moe_route/bf16/2560` | `two_columns` divides the BF16 router logits across two-token tiles. The last block selects the experts after all tiles finish. | Three to eight tokens with 256 or 512 experts. Calibration checks expert IDs, weights and shared gates bit for bit. |
| `q6_head/248320x2048` | native Q6 vocabulary head, per-row GEMV at widths 1–2 and small-T MMA at widths 1–8 | widths 1 to 8 |
| `q6_head/248320x5120` | the Q6 vocabulary head's per-row GEMV (`gemv`, widths 1 and 2) or small-T MMA (`small_t`, widths up to 32) | widths 1 to 32 |
| `q8_ksplit/<rows>x<k>` | the four-K-warp form (`kw4`: at most 128 registers a thread, four CTAs an SM) of the 8-column tile of the Q8 G32 K-split contraction, which MTP heads, DFlash2 drafters and Q8 heads run, instead of the route's own schedule | the eleven contraction shapes of those layers, widths 1 to 8 |
| `unified/q4_q5_attn_input`, `unified/q4_q5_gdn_input`, `unified/q4_linear_swiglu`, `unified/q4_linear_add`, `unified/q5_linear_add/5120x<k>` | upstream's routes for the fused groupwise projections over the unified Linear templates (`unified`) instead of this line's own | the model shapes, widths 1 to 64 (the small-T launches only where those are all the switch covers) |
| `nvfp4_general_mid/<rows>x<k>` | NVFP4 products whose geometry has no route table: Muse Glimmer's projections and head, and a tensor-parallel rank's share. `c24`, `c32`, `c40`, `c48`, `c56` and `c64` stage two 16-row tiles a block over that many columns | 17 to 64 columns of seven shapes; any other geometry takes the entry of the nearest one. Calibration requires the compiled route's FP32 bits |
| `nvfp4_general_prefill/<rows>x<k>` | `packed`: the same products past 128 columns with one activation stage and three blocks an SM | 256 to 4,096 columns of the same shapes without the head; exact FP32 bits |
| `fractional_q4/vector` | Muse Glimmer's packed INT4 products of one token, and of any count on cards before sm_80: `r2`, `r4` and `r8` give a warp that many output rows, which share its activation reads | one token (1, 8 and 16 before sm_80) at 39,936x6,656; exact FP32 bits |
| `fractional_q4/matrix` | `prefetch4`: the same products at 2 to 16 tokens in the `fractional_q4_g256_mma` packing read four k-steps of codes ahead instead of eight | 4 to 16 tokens at the same shape; exact FP32 bits |
| `muse_paired_rows/int8` | `single`: verification rows of one Muse Glimmer sequence read their common INT8 keys and values one by one instead of in pairs, which every card does by default from 16,384 positions on ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification)) | end to end at 8 and 16 rows; `ninfer-calibrate` does not measure it |
| `mistral5_fast_prefill/dense` | `bf16`: the text matrices of Mistral 5 keep BF16 under `--fast-prefill` | end to end on the RTX A6000; `ninfer-calibrate` does not measure it |
| `unified/nvfp4_attn_input`, `unified/nvfp4_gdn_input`, `unified/nvfp4_linear_add`, `unified/nvfp4_linear_swiglu` | the switch of the NVFP4 fused projections onto the unified Linear templates (`unified`) instead of this line's own chain. Under the A16 policies both chains are registered at every width a fused launch serves, so a key names a chain rather than a width | the model shapes, widths 1 to 1024. The two chains share the T = 1 decode kernel and, above the own small-T ceiling (32 columns; 16 for SwiGLU), the same wide fused A16 MMA, so what the key really decides is the small-T band: this line's own small-T kernels against the unified SIMT and sliced-K ladder |
| `nvfp4_int8/attn_input`, `nvfp4_int8/gdn_input`, `nvfp4_int8/linear_add`, `nvfp4_int8/linear_swiglu` | the same switch for the NVFP4 fused projections under `--nvfp4-w4a8-int`, where the activation is quantised to s8 and the stored E2M1 codes feed the s8 tensor cores. The band chooses the wide mainloop -- this line's own MMQ against the unified grouped ladder -- while the narrow band runs the matching row-form kernel under either answer: MMVQ up to 8 columns where the band answers `legacy`, the unified narrow kernel at the call's exact width up to 16 where it answers `unified`. Kept apart from the `unified/nvfp4_*` keys above so calibrating one family never overwrites the other | the model shapes, widths 1 to 1024 at all four keys: this family pads its token tile instead of stopping at a small-T ceiling, so the SwiGLU key covers the whole sweep too |
| `unified/q4_linear_topk`, `unified/q8_*`, `unified/fp8_*`, `unified/bf16_*`, `unified/context_kv_materialize` | the same switch for the Q4 top-k head, the Q8 fused projections (attention and GDN inputs, LinearAdd, pair, SwiGLU, top-k, grouped convolution, context-KV materialization), the FP8 fused projections (attention and GDN inputs with their conv forms, LinearAdd, SwiGLU, the FP8 top-k), and the BF16 attention input and LinearAdd | not calibrated: the built-in RTX 3090, 4090 and 5090 profiles carry the widths where each Op's benchmark ran faster on the unified routes over two rounds per table (at least 3 % over the geometric mean, no case more than 3 % slower), and keep them under a calibrated file entry; elsewhere a hand-edited profile entry or `NINFER_LINEAR_ROUTES` sets them. Those benchmarks ran to width 1024: a wider FP8 call with A16 activations (every FP8 call of a build other than `120a`, which alone carries the FP8 A8 routes) takes the unified LinearAdd and SwiGLU, and the unified pure Linear, where no profile band reaches its width, because the legacy A16 routes run it in 4-token passes that each read the whole weight |
| `w4_cublas/<op>`, `w4_cublas/<op>/a8` | with `--prefill-cublas`, whether a prompt call of each projection (`q4_linear_swiglu`, `linear_add/5120x17408`, `linear_add/5120x6144`, `q4_q5_gdn_input`, `q4_q5_attn_input`) takes the cuBLAS route (`on`, `off`): the plain key at widths the integer A8 mainloop cannot take, `/a8` at the multiples of its 128-column tile. Where no band reaches a width, calls of 512 columns and more take the route; no band sends a call of 128 columns or fewer (a decode or verify round) to it | widths 136 to 1,500, and 256 to 2,048 under `/a8` |
| `gdn_two_stage/h<value heads>` | the two-stage GDN prefill (fused Q/K normalization and control preparation, then one FP32-state recurrence that also writes the output) instead of the WY/state-passing/output pipeline | prompts of 16 to 8192 tokens, 48 and 32 value heads |

`NINFER_SMALLT_PV_F16`, `NINFER_PROMPT_PV_F16`, `NINFER_PROMPT_PACK_GQA`, `NINFER_PROMPT_FAST` and
`NINFER_GDN_TWO_STAGE` (`0` or `1`) override the profile for their route; `NINFER_PROMPT_SPLITS=0`
turns the prompt key splits off and `N` forces N splits wherever a call may split; `NINFER_LINEAR_ROUTES`
(`legacy` or `unified`) takes one table for every Linear shape and every `unified/*` switch. `--fast-prefill-kernel` turns the fast prompt kernel on regardless.

## Dexter INT8 products

The RTX 3060 profile sets `dexter_int8_product` to `banded` for large products on
[long passes](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#int8-on-the-rtx-3060).
This entry comes from timing whole executor steps. The calibrator does not set it.

## Q8_0 vector projections

Dense and MoE models use the same schedule for individual Q8_0 projections. Fused SwiGLU,
grouped products and routed experts use separate kernels. The schedule changes which warp
owns each row. It preserves the order of arithmetic within the row and the output format.

The RTX 3090 profile selects `aligned_w1` for 1–6 columns and `w1` for 7–8. Other built-in
profiles keep four warps for this key. On an RTX 3090 at 350 W (Linux, CUDA 12.8, `sm_86`),
the public BF16 Linear Op used synthetic Q8_0 weights and a cold L2 cache. Each case compared
four warps, `w1` and `aligned_w1` in that order and then in reverse, with 30 timed launches
per position. Each time is the mean of the two medians. Negative changes mean less time.

| Cases | Faster / equal / slower vs. four warps | Median time change | Best | Worst |
| --- | ---: | ---: | ---: | ---: |
| Six calibration shapes, 1–8 columns | 47 / 1 / 0 | −8.05% | −27.36% | 0% |
| Eight [shape-specific projections](#what-is-calibrated), 1–2 columns | 13 / 3 / 0 | −2.31% | −12.50% | 0% |

Across all 64 cases the median change was −6.79%. At 4608×5120 with eight columns the time
fell from 54.272 to 39.424 µs. A fixed `w1` was slower in 11 cases (up to 8.63%) and a fixed
`aligned_w1` in one (4.53%). These figures cover the projection alone.

The probe reuses one packed weight buffer across all six shapes. It needs about 541 MiB of
device memory in addition to the calibration timer and about 537 MiB of temporary host memory.
Use `--device-profile calibrate` to refresh a complete profile. To measure this key alone,
run `ninfer-calibrate --only gguf_vector/q8_0 --out q8.json` with a separate output file
so that a partial run cannot replace a profile from an older catalog.

## Batch composition

A profile picks each width's fastest schedule, and schedules differ in the order in which they sum.
A step that serves four requests runs the projections at width four and splits the attention
differently from a step that serves one, so a request's numbers depend slightly on what shares its
steps, and a greedy answer can change where its two most likely tokens are nearly tied. In a check
on an RTX 5090 (Ternary Bonsai 2, four lanes), one request sent four times at once matched its lone
answer in one copy of four with the built-in profile, and in all four with `--device-profile off`
and `NINFER_PREFILL_ALIGN=0` (the compiled routes and requested chunks) or without the profile's ternary small-T
routes; four different documents at once matched their lone answers in one or two of four with the
profile and in three or four without it. The answers that differ part at such a word and stay
equivalent: four 60,000-token needle documents served at once returned all twelve codes in order,
with and without speculation, on `rk8v4` and `rk4v4`. Where answers should depend on batch
composition as little as possible, run with `--device-profile off` and `NINFER_PREFILL_ALIGN=0`.

## Sizes derived from the device

Some launch sizes follow the device directly and need no profile:

- **Prefill chunk.** `--prefill-chunk` is adjusted to the nearby multiple of 128 whose
  prompt-attention grid leaves the least of its last wave idle on this GPU (see
  `causal_softmax_attention_prompt_aligned_chunk`); `NINFER_PREFILL_ALIGN=0` keeps the requested
  chunk.
- **Wave counts.** The chunked GDN output kernel and the sparse-MoE prefill size their grids from the
  SM count and the kernel's occupancy, and the small-T attention holds its split count to whole waves
  of the device.

## Projection, sparse attention and expert candidates

The following profile entries are available for qualification. The built-in profiles use the
compiled routes for these entries. Start from an explicit profile file produced by `ninfer-calibrate --out PATH`. Add the candidate
only after comparing it with the compiled route on the same GPU, shape and workload. Each rank and pipeline
stage reads the profile of the device executing the Op.

| Key | Band axis and schedules |
| --- | --- |
| `bf16_projection/<output>/<N>x<K>/<stride>` | Token count. `lt` selects a zero-workspace cuBLASLt algorithm for an aligned BF16 product with FP32 accumulation. The output is `bf16` or `fp32`. The candidate applies to native BF16 projections, GGUF's dequantized projections and wide hyper-connection products on Ampere and newer. Graph capture reuses a plan prepared on the same device by an eager call, or takes the existing GEMM. |
| `gguf_matrix_tile/<type>/<N>x<K>` | Token count. `16`, `32`, `64` or `128` select the number of columns per MMQ tile. `type` is the GGUF block type ID, for example 8 for Q8_0 and 23 for IQ4_XS. The same geometry drives the fixup query and the launch. |
| `gguf_moe_tile/<type>/<N>x<K>/<active>` | Upper-bound average pairs per expert, rounded up. `active` is the call's upper bound on active experts. The same tile values apply to the routed Q8 activation path. `gguf_moe_tile_fp4` uses the same key suffix for routed FP4 activations on Blackwell. Eligibility depends on the type, row geometry and device. The tile's existing async loader checks also apply. |
| `gguf_latent_reduce/<width>/<groups>/<scaled-or-unscaled>` | Token count. `vec4` loads four adjacent rows before the per-pair fixed-point addition to the selected latent group. |
| `sparse_attention/<format>/<page>/<heads>x<group>/<split-or-simt>` | Token count. `packed` selects FP16-pair decoding in the SIMT path for `int8` or `rk8v4`. `scalar` selects the corresponding FP32-product decode in the same path. Without either, calls of more than eight tokens run on tensor cores where the card's generation is faster there. `page` is 64 for resident pages or 4 for the stream pool. `heads` counts local KV heads and `group` counts query heads per local KV head. `split` applies to up to eight queries. |

The sparse-attention and hyper-connection keys cover the Qwen4 and Flash-Next contracts where the
corresponding Ops exist. Dense attention's existing packed INT8 value route shares the codec.
The GGUF tile keys also apply to other model families where their projections reach MMQ. The
latent reduction key applies to Edge0's GGUF expert banks where the Op materializes the down
products; decode and CPU expert products keep their own routes.

## Qwen4 serving on the RTX PRO 5000

The 48 GB RTX PRO 5000 Blackwell profile adds 12 measured keys at 300 W. With
Qwen4-35B-A3B Q8_0 and an IQ4_NL n-gram table, the server produced 456.1 → 458.4
output tokens/s at eight slots and 437.1 → 441.1 at sixteen. Both builds used the
one-token hyper-connection schedule for plain decode. The comparison added only the
12 keys. It tests the set as a whole. This model does not use a Q6 head.

Two runs in opposite order on Linux with CUDA 13.4, INT8 KV, greedy decoding without
drafts or prompt reuse, included prompt time. Waves combined 80-token prompts,
partially filled slots, mixed lengths and 480-token prompts. All 376 responses matched
by token ID. Both runs gained overall at each width (+0.35% and +0.67% at eight,
+1.15% and +0.71% at sixteen). Eight of 22 waves slowed down at eight slots and four
of 18 at sixteen, by up to 3.64%. At sixteen slots the longest gap between chunks
grew from 202.5 to 210.2 ms. At one slot, seven prompts per run gave 102.8 tokens/s
in both cases after rounding (−0.03%).

## Plain decode graphs on Qwen4-35B-A3B

The `qwen4_plain_graphs/int8/h2048` key uses the configured sequence count.
With `on`, the engine captures a graph for each fixed group of up to eight slots at startup.
This requires GGUF experts on one device, INT8 KV, CUDA graphs, no loop adapter and no
active MTP or block drafter. A partial batch or a different order of slots runs eagerly.
Capture stops when the device has less than 320 MiB free, or a group has too little context
left during warm-up. No graph is captured in response to a request.

The RTX 4090 profile enables this at 2, 4, 8 and 16 slots. With the UD-IQ4_XS
conversion, BF16 table, 1024-token chunks, 2048 context and no speculation, on Linux
with CUDA 12.9 at 450 W, two runs per schedule, total output tokens divided by the time
from sending the wave to its last token:

| Slots | Prompt + output per client | Eager tok/s | Fixed groups tok/s | CUDA graph memory, MiB |
|---:|---|---:|---:|---:|
| 2 | 80 + 144 | 283.6 | 349.5 | 8 to 18 |
| 4 | 80 + 144 | 406.1 | 472.9 | 8 to 20 |
| 8 | 80 + 144 | 551.0 | 628.8 | 8 to 20 |
| 16 | 60 + 80 | 469.6 | 512.8 | 8 to 34 |

Both schedules use groups of up to eight. Greedy tokens matched. With 16 slots and
mixed inputs of 64 to 1,720 tokens the rate went from 240.9 to 243.8 tok/s. With
eight slots and two or four clients, partial waves lost 0.6 to 0.7% in aggregate.
On one repeated eight-client workload throughput rose 13.6% but the largest interval
between output chunks went from 64 to 132 ms. The two- and four-slot comparisons
ran in reverse order on the second pass. At eight and sixteen slots the initial
profile file was ignored. The table uses the corrected runs of the affected arms.

## Grouped attention on Qwen4-35B-A3B

The `qwen4_sparse_rows/int8/h2048` key uses the configured sequence count.
With `on` and the plain graph profile above, a group of two to eight single-token
rows with resident INT8 KV takes two attention launches per layer. One computes
partial softmaxes. The other merges them. Each row has its own position, KV planes
and list of blocks. Appends and block selection still run per request.

On an RTX 4090 at 450 W with CUDA 12.9.1 on Linux, both builds used the same
UD-IQ4_XS weights, BF16 table on disk, 2048 positions per slot, prompt chunks of
1024 tokens, warmed graphs and no speculation or prefix reuse. Each server ran
full waves of 80+80 and 480+64 tokens, mixed prompts of 64 to 1720 tokens with 64
output tokens, and partial waves of 96+96 where applicable. The order was ABBA.
The rate divides total output tokens by total wave time. All output token IDs
matched. The last two columns give client time to first nonempty fragment in ms.

| Slots | Requests per build | Separate tok/s | Grouped tok/s | Paired rate changes | Median | p99 |
|---|---|---|---|---|---|---|
| 4 | 52 | 348.1 | 363.8 | +3.92%, +5.14% | 124.4 to 115.4 | 848.2 to 823.5 |
| 8 | 156 | 472.0 | 490.5 | +4.67%, +3.17% | 158.4 to 161.6 | 1841.4 to 1806.9 |
| 16 | 220 | 402.5 | 423.2 | +5.26%, +5.02% | 465.4 to 440.3 | 3472.4 to 3240.5 |

The RTX 4090 profile enables grouped attention at 4, 8 and 16 slots. At two slots the
rate fell from 298.5 to 295.1 tok/s over 24 requests per build (+1.91% and −4.03%
in the two pairs). The profile keeps separate launches there.

At the three enabled settings, full 80+80 waves gained in both pairs. At eight
slots a four-request wave lost 0.81%
in one pass and gained 5.73% in the other. The mixed wave lost 1.28% in one and gained
1.73% in the other. Its p99 rose from 1851 to 1882 ms. At four slots with two active
requests, p99 rose from 90 to 102 ms. At 16 slots the longest pause between response
fragments rose from 115 to 164 ms on a mixed wave. Peak device usage sampled after the
waves was within 2 MiB in every pair of workload summaries.

## Qwen4 prompt injection

On the RTX 4090 the built-in profile fuses stack normalization and Q8_0 injection for
384 to 512 columns at hidden size 2048. It reuses the low-rank scratch space. Other widths
keep the compiled route.

On a 450 W RTX 4090 (CUDA 12.9), Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, 512-token chunks,
one request at a time, no drafts or prefix reuse, three code excerpts per length and two
runs per route in reverse order, the mean prompt time fell from 55.22 to 54.71 ms at
384 tokens, 65.02 to 64.23 ms at 512, and 817.63 to 801.33 ms at 8,192. The 1,024 and
4,096 token prompts also improved. All 30 pairs in this range were faster by 0.4 to 2.4%.
At 64 to 256 tokens individual runs took up to 2.4% longer. The four greedy output tokens
matched for every pair. This selects a prompt kernel only.

## Selective KV staging

The manual policy key `kv_stream/selected/int8/h2` uses the number of preceding positions
as its axis. A band of `on` lets a streamed Qwen4 or Flash-Next layer with two INT8 KV heads
stage the 64-position pages its sparse attention reads. The RTX 4090 uses `on` and the RTX 3090 uses
`on128` from 196,608 through 262,144 positions. The latter limits the copy to at most
128 queries. Neither profile needs a hardware modification.

This applies to a partial prompt chunk of 64 to 257 queries with a 512-block budget, outside
the residency pool and without a reusable contiguous stage. A full chunk keeps the contiguous
copy. Tensor parallelism keeps resident KV. For a paired measurement,
`NINFER_KV_SELECTIVE_STAGE=0` forces the contiguous copy and `1` forces the page copy on
eligible partial chunks without consulting the profile, storage or history band.

See the [request measurements](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#selective-kv-staging).

## SparseMoe policy keys

SparseMoe, with resident or streamed experts, reads two optional keys outside automatic
calibration:

- `sparse_moe/prefill/<codec>` (`q4-q5`, `q4-q6`, `q8-q8`, `nvfp4`): a band ending at 1 stores the
  token count from which calls take the prefill route instead of Small-T. Accepted values are 2 to
  47 (13 to 47 for NVFP4); anything else keeps the compiled frontier. The workspace query and the
  launch read the same value.
- `sparse_moe/prefill-tiles/q4-q5` and `/q4-q6`, with T as the axis: `narrow` or `wide` forces the
  prefill tile width; an empty schedule keeps the automatic choice.

The built-in profiles use two of them. The V100-SXM2-32GB takes Small-T up to T=32 for Q8 experts
(frontier 33): eight Qwen3.6-35B-A3B requests with three MTP drafts and 512-token prompts produced
2.2% more tokens per second with identical outputs. The RTX 5090 takes the narrow Q4+Q5 tile at
T=1024 (the default prompt chunk): whole generation ran 0.5% faster with identical outputs.
`ninfer_sparse_moe_bench --candidate` and `ninfer_sparse_moe_test --candidates-only` compare and
qualify the candidates a profile may name.
