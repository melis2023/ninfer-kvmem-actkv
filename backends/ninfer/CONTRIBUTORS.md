# Contributors

NInfer-all is maintained by [iamwavecut](https://github.com/iamwavecut). It grew from
[Neroued/ninfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line that
[Don-Chad](https://github.com/Don-Chad/ninfer-3090) started and
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) continued (v0.12.0 and the
multi-GPU pipeline stages, most of both by [Warlax](https://github.com/WarlaxZ)), and it carries
work from the forks and pull requests listed below. Ported commits keep their authors and name
their source commit, so `git log` is the complete record; this page keeps the credit visible.

## Pull requests merged into the NInfer-3090 line

| Contributor | Contribution | Pull request |
| --- | --- | --- |
| [airtonix](https://github.com/airtonix) | Linux and Docker build and release support | [#1](https://github.com/Don-Chad/ninfer-3090/pull/1) |
| [justinlime](https://github.com/justinlime) | NixOS build support | [#5](https://github.com/Don-Chad/ninfer-3090/pull/5) |
| [sry9681](https://github.com/sry9681) | Device-wide GPU-memory startup fix | [#6](https://github.com/Don-Chad/ninfer-3090/pull/6) |
| [ColeWheatley](https://github.com/ColeWheatley) | SM86 runtime/GDN fixes, ECC diagnostics, and GeForce-safe Docker support | [#7](https://github.com/Don-Chad/ninfer-3090/pull/7) |
| [iamwavecut](https://github.com/iamwavecut) | swscale destination-alignment JPEG safety fix | [#11](https://github.com/Don-Chad/ninfer-3090/pull/11) |
| [nasedkinpv](https://github.com/nasedkinpv) | Tool-call parser crash fix | [#12](https://github.com/Don-Chad/ninfer-3090/pull/12) |
| [wmehanna](https://github.com/wmehanna) | In-place system-turn rendering for Claude Code prefix reuse | [#13](https://github.com/Don-Chad/ninfer-3090/pull/13) |
| [mgscreativa](https://github.com/mgscreativa) | Thinking-budget boundary fix; premature KV-loan race diagnosis and gate fix behind a vision `std::bad_alloc`; the lost wakeup that hung Flash-Next's long prefills with host experts; the `mxfp8` format and Inkling 2's converter storing its exact BF16 expert banks in it | [#156](https://github.com/ashalliants/ninfer-3090/pull/156), [#138](https://github.com/ashalliants/ninfer-3090/pull/138) (kept in [#145](https://github.com/ashalliants/ninfer-3090/pull/145)), [#243](https://github.com/iamwavecut/ninfer-all/pull/243), [#476](https://github.com/iamwavecut/ninfer-all/pull/476) |
| [liqlos](https://github.com/liqlos) (Aleksei Bukhalov) | GGUF matrix products that store BF16 after the stream-K reduction, Q4_K and Q6_K vector loads shared across lanes, and Q4_K matrix tiles staged through `cp.async` for dense layers and routed experts | [#127](https://github.com/iamwavecut/ninfer-all/pull/127), [#134](https://github.com/iamwavecut/ninfer-all/pull/134), [#257](https://github.com/iamwavecut/ninfer-all/pull/257) |
| [eruca](https://github.com/eruca) | A second window of hits for a document asked about every round, and the Host-tier workloads that showed fewer conversations cached with 4 GiB than with 2 GiB | [#256](https://github.com/iamwavecut/ninfer-all/pull/256) |
| [dzaurov](https://github.com/dzaurov) | Default device snapshot slots that give way to the KV capacity, `output_config.effort` beside disabled Thinking in the Messages API, the n-gram writer interop test's skip without its Python modules, and the RTX 5080 field report | [#283](https://github.com/iamwavecut/ninfer-all/pull/283), [#284](https://github.com/iamwavecut/ninfer-all/pull/284), [#285](https://github.com/iamwavecut/ninfer-all/pull/285) |
| [CommanderTurtle](https://github.com/CommanderTurtle) | System One `box` questions: normalized bounding boxes read as four coordinate distributions, and images kept through the digits of a long label; Q8_0 n-gram tables kept as stored, the FP16 KV cache, and zstd-compressed System One requests | [#362](https://github.com/iamwavecut/ninfer-all/pull/362), [#372](https://github.com/iamwavecut/ninfer-all/pull/372), [#652](https://github.com/iamwavecut/ninfer-all/pull/652) |
| [fakezeta](https://github.com/fakezeta) | Qwen3.8-27B GGUFs with a condensed vocabulary: token tables and output heads padded to whole 128-row tiles, and the tokenizer, configuration ids and proposal ranking moved to the condensed ids | [#359](https://github.com/iamwavecut/ninfer-all/pull/359) |
| [lededev](https://github.com/lededev) | The `sm_89` FP8 fast prompt kernel with a shared split-merge route, and the HTTP graceful stop (`POST /shutdown` behind `--admin-token`); the `sm_89` FP8 prefill route of the dense projections, Qwen4-35B-A3B's routed FP8 experts on E4M3 tensor cores, and their host and disk placement | [#333](https://github.com/iamwavecut/ninfer-all/pull/333), [#414](https://github.com/iamwavecut/ninfer-all/pull/414), [#808](https://github.com/iamwavecut/ninfer-all/pull/808), [#827](https://github.com/iamwavecut/ninfer-all/pull/827), [#830](https://github.com/iamwavecut/ninfer-all/pull/830) |
| [cedrik-fuoco](https://github.com/cedrik-fuoco) | The CUDA Graph reserve of Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 charged only where the graphs run, and the Inkling 2 Mini field report on an 8 GB RTX 3070 Ti under Windows 11 | [#467](https://github.com/iamwavecut/ninfer-all/pull/467) |
| [hksdpc255](https://github.com/hksdpc255) | The built-in device profiles and the tensor-parallel stage runtime compiled by Clang with libstdc++, and LLD links of builds of several architectures; static CUDA runtime and cuBLAS links | [#474](https://github.com/iamwavecut/ninfer-all/pull/474), [#481](https://github.com/iamwavecut/ninfer-all/pull/481), [#589](https://github.com/iamwavecut/ninfer-all/pull/589), [#475](https://github.com/iamwavecut/ninfer-all/pull/475) |
| [volkermauel](https://github.com/volkermauel) (Volker Mauel) | Inkling 2's int8 and rk8v4 key and value plane stores in one launch, and its key and value taps in one batch; quantized key and value planes for Inkling 2's full-attention visits and their shared page pool | [#473](https://github.com/iamwavecut/ninfer-all/pull/473), [#393](https://github.com/iamwavecut/ninfer-all/pull/393), [#487](https://github.com/iamwavecut/ninfer-all/pull/487) |
| [hshamilt](https://github.com/hshamilt) (Howard S. Hamilton) | Flash-Next and Edge0 host experts read by kernels at the pinned block's device address under WDDM, which ended their startup fault on Windows | [#478](https://github.com/iamwavecut/ninfer-all/pull/478) |
| [Lanzyu369](https://github.com/Lanzyu369) (Lanz Yu) | Qwen3.8-Flash-Next's and Qwen4's Vision tower kept in pinned host memory and streamed a block at a time through a device window (`--vision-residency overlay`) | [#642](https://github.com/iamwavecut/ninfer-all/pull/642) |
| [timothystewart6](https://github.com/timothystewart6) (Timothy Stewart) | Serving with no waiting requests (`--max-pending-requests 0`), for a router in front of several servers | [#689](https://github.com/iamwavecut/ninfer-all/pull/689) |
| [spk-c](https://github.com/spk-c) | Ada Tensor Core and GGUF MMQ paths and page-selective staging for streamed sparse attention | [#679](https://github.com/iamwavecut/ninfer-all/pull/679), [#728](https://github.com/iamwavecut/ninfer-all/pull/728) |
| [danielwsky](https://github.com/danielwsky) | Several long-context sequences of the Qwen4 family on one card: snapshots in pinned host memory, one streamed key and value pool a layer a shared context store and compact pooled index keys | [#849](https://github.com/iamwavecut/ninfer-all/pull/849), [#850](https://github.com/iamwavecut/ninfer-all/pull/850), [#851](https://github.com/iamwavecut/ninfer-all/pull/851), [#944](https://github.com/iamwavecut/ninfer-all/pull/944) |
| [hermes-pimentel](https://github.com/hermes-pimentel) | The HTTP 500 after an aborted prefill under MTP | [#4](https://github.com/iamwavecut/ninfer-all/pull/4) |
| [wongkiller](https://github.com/wongkiller) | The row pitch of structured drafts across speculative widths | [#5](https://github.com/iamwavecut/ninfer-all/pull/5) |
| [witherhoard99](https://github.com/witherhoard99) | The token embedding in host memory (`--embedding-residency host`) | [#155](https://github.com/iamwavecut/ninfer-all/pull/155) |
| [spawn-guy](https://github.com/spawn-guy) | The Windows installer script | [#182](https://github.com/iamwavecut/ninfer-all/pull/182) |
| [bonald](https://github.com/bonald) | Context snapshots without the per-turn copy to host memory in five families, and Inkling 2's early reasoning close | [#405](https://github.com/iamwavecut/ninfer-all/pull/405) |
| [mr-september](https://github.com/mr-september) | Vector-role tensors of any GGUF block type in conversion | [#423](https://github.com/iamwavecut/ninfer-all/pull/423) |
| [Huascar321](https://github.com/Huascar321) | Constrained requests that keep their own messages (`--no-structured-output-instruction`) | [#439](https://github.com/iamwavecut/ninfer-all/pull/439) |
| [CopperMine-bg](https://github.com/CopperMine-bg) | The measured Q8_0 conversion of Qwen3.8-Flash-Next with Vision | [#617](https://github.com/iamwavecut/ninfer-all/pull/617) |
| [ltlly](https://github.com/ltlly) | The Vision token limit and preprocessing threads applied to Flash-Next and Qwen4 | [#708](https://github.com/iamwavecut/ninfer-all/pull/708) |
| [deepinsideDrury](https://github.com/deepinsideDrury) | BF16 products that run without cuBLAS when its handle cannot be created | [#742](https://github.com/iamwavecut/ninfer-all/pull/742) |
| [Howerlock](https://github.com/Howerlock) | Streamed sparse-attention KV on two tensor-parallel GPUs, adaptive video geometry and the Vision embedding cache | [#698](https://github.com/iamwavecut/ninfer-all/pull/698), [#730](https://github.com/iamwavecut/ninfer-all/pull/730), [#789](https://github.com/iamwavecut/ninfer-all/pull/789) |
| [JohnMikron](https://github.com/JohnMikron) | Windows builds against a standard vcpkg zlib, Hub paths with native separators, and tests that hold on Windows and cards before Blackwell. Block scheduling for Dexter INT8 products on the RTX 3060. PTQ1_0 vector kernels on the RTX 3060 and single-pass matrix tile loading | [#777](https://github.com/iamwavecut/ninfer-all/pull/777), [#793](https://github.com/iamwavecut/ninfer-all/pull/793), [#795](https://github.com/iamwavecut/ninfer-all/pull/795), [#797](https://github.com/iamwavecut/ninfer-all/pull/797), [#807](https://github.com/iamwavecut/ninfer-all/pull/807), [#935](https://github.com/iamwavecut/ninfer-all/pull/935), [#1067](https://github.com/iamwavecut/ninfer-all/pull/1067), [#1079](https://github.com/iamwavecut/ninfer-all/pull/1079) |
| [FutoTan](https://github.com/FutoTan) | DeepSeek-V4.1's fused vector SwiGLU, local expert-route sort and unrolled Sinkhorn step, its decode exchange through mapped host memory, grouped Q5_K attention outputs and calibrated single-warp Q8_0 projections | [#792](https://github.com/iamwavecut/ninfer-all/pull/792), [#816](https://github.com/iamwavecut/ninfer-all/pull/816), [#861](https://github.com/iamwavecut/ninfer-all/pull/861), [#926](https://github.com/iamwavecut/ninfer-all/pull/926) |
| [Flo5k5](https://github.com/Flo5k5) | Strict tool calls that end open thinking | [#860](https://github.com/iamwavecut/ninfer-all/pull/860) |
| [TVHACKS](https://github.com/TVHACKS) | Shared parsing of artifact directories, device weight read-ahead and parallel pinning of host buffers | [#929](https://github.com/iamwavecut/ninfer-all/pull/929), [#930](https://github.com/iamwavecut/ninfer-all/pull/930), [#942](https://github.com/iamwavecut/ninfer-all/pull/942) |

## Work carried from other forks

| Source | Contribution |
| --- | --- |
| [TertiumOrganum1/ninfer-3090](https://github.com/TertiumOrganum1/ninfer-3090) | the `rk4v4-e8` KV cache, the 128x64 int8 tile for ternary prefill, tool-call recovery, shared-capture surplus handling, `sm_120a` on the `mma.sync` path |
| [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) (UDPSendToFailed, Daniel Parker, Matt Anderson, keylimesoda, Sergiusz Michalik) | the E8-lattice KV codecs and `rk2v4-e8`, the whole-program CUDA build, shared-memory scale reads in INT8 attention, keys past 262,144 and four times the native window with YaRN, SFU sigmoid/SiLU/softplus, `TCP_NODELAY`, the WDDM evictable budget and DirectStorage restores on Windows, MTP windows up to 15, `/metrics`, `/slots` and `/props`, the compiled-in WebUI, split compilation |
| [IMGillusion/ninfer-disk-kv](https://github.com/IMGillusion/ninfer-disk-kv) | the disk KV tier and `--context-cache-policy rolling` |
| [kido5217/frinfer](https://github.com/kido5217/frinfer) (Fedor Suchkov) | token log probabilities on Chat Completions and Responses |
| [MirkoCovizzi/ninfer-rtx5090-mobile](https://github.com/MirkoCovizzi/ninfer-rtx5090-mobile) | adaptive MTP |
| [Wallawalla47/ninfer-custom](https://github.com/Wallawalla47/ninfer-custom) and its successor [Infernix](https://github.com/wallawalla47/infernix) (Ian Ranson, Duncan Betts, Fedor Suchkov) | the fast INT8 and NVFP4 prompt-attention kernels, the hybrid prefix cache, n-gram copy drafting (with remesis), recency eviction, Device KV lease growth, the Host cache budget, automatic long anchors, `--assistant-prefill`, grouped `--help`, levelled logs, programmatic dependent launches, split-KV attention for short prefill steps, ModelOpt and Quasar NVFP4/FP8 conversion, a native Windows build, the reasoning-loop guard, FP32 head logits, the lossless `bf16p` KV form |
| [gzenz/ninfer](https://github.com/gzenz/ninfer) (Gideon Zenz, David Oelfke) | thorough admission search, value-aware demotion, concurrent prefill, worker out-of-memory recovery, the MTP attention window, post-thinking sampling, `GET /stats` and the `tools/monitor` dashboard, request-log rotation, derived session keys, CPU Vision, RoPE position interpolation, branch anchors, PackGQA |
| [tmark00/ninfer](https://github.com/tmark00/ninfer) | table-decoded E8 roots, the SM-count RMSNorm cutoff, the WebUI MCP proxy |
| [A. Ugryumov](https://github.com/quardex) (quardex/ninfer-all) | the Turing (`sm_75`) build: its MMA forms, BF16-cache attention on FP16 tensor cores, every KV coding in 64 KiB of shared memory, the Turing path of the Q8 K-split contraction and the TITAN RTX profile; the GPU clock floor (`--gpu-clock-floor`) and Flash-Next past its native window with YaRN ([#69](https://github.com/iamwavecut/ninfer-all/pull/69), [#122](https://github.com/iamwavecut/ninfer-all/pull/122)) |
| [2-com-org/ninfer-qwen](https://github.com/2-com-org/ninfer-qwen) (Micky Zhang) | host-side time to first token: the n-gram index on zero pages and built beside the prefill, NFC normalization only between NFC boundaries, Jinja `strip` over the trimmed characters, word-wide prefix shortlist digests, the small-T attention modules loaded at Program startup |
| [Dylan997S/ninfer-dspine-rtx5090](https://github.com/Dylan997S/ninfer-dspine-rtx5090) | DSpine on the Qwen3.5 core: the split of its code bridge into Ops and the table form of its refinement, adapted to this tree |
| pelebel, natpate | openable server URLs and CORS preflight echoes |
| Matt Anderson | wide Q5 split tiles and an idle Engine that fails only the request it cannot place |
| hyz615, lededev, NikolaFC | schema assertions in constrained decoding; the disk tier persisted on an orderly stop and MSVC-safe test builtins; Q8_0 `ssm_alpha`/`ssm_beta` in GGUF conversion |
| [b1231227](https://github.com/b1231227) | a BF16 output head in the dense GGUF recipe, and the native re-quantisation of a GGUF that exposed `ssm_out`'s stored column order ([#185](https://github.com/iamwavecut/ninfer-all/pull/185)) |
| [13thblade/ninfer-all-nvfp4](https://github.com/13thblade/ninfer-all-nvfp4) (13thblade) | NVFP4 weights on GPUs without FP4 tensor cores: the wide W4A16 kernels and the W4A8 int8 routes (`--nvfp4-w4a8-int`, `--nvfp4-w4a16`) with their tensor-parallel shares, and the integer E2M1/E4M3 expansions of the NVFP4 and FP8 KV caches |
| [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) (AshAlliants) | the prefill stall budget (`--prefill-stall-budget-ms`); Inkling 2's BF16 expert banks held exactly as MXFP8 ([ashalliants/ninfer-3090#584](https://github.com/ashalliants/ninfer-3090/pull/584)) |
| [ahostbr](https://github.com/ahostbr) | the DeepSeek-V4.1 prefill proposals behind the decoder blocks' prompt tail, the IQ1_M matrix route of routed experts and the Engram rows read once and ahead ([#238](https://github.com/iamwavecut/ninfer-all/issues/238), [#239](https://github.com/iamwavecut/ninfer-all/issues/239), [#240](https://github.com/iamwavecut/ninfer-all/issues/240)) |
| [uos1231234](https://github.com/uos1231234) | the Inkling 2 Mini field report on two Tesla T10s without peer access, with its retrieval benchmark runner ([#436](https://github.com/iamwavecut/ninfer-all/issues/436)); the grouped BF16 GEMV's product selection without a stack frame ([#565](https://github.com/iamwavecut/ninfer-all/issues/565)) |
| [CommanderTurtle/decisive-ninfer](https://github.com/CommanderTurtle/decisive-ninfer) (CommanderTurtle) | the first `/v1/decision` and `/v1/systemone` adapters for NInfer, proposed upstream as [Neroued/ninfer#387](https://github.com/Neroued/ninfer/pull/387), which inspired the typed decisions here |
| [LuckyKo/ninfer-all](https://github.com/LuckyKo/ninfer-all) (LuckyKo) | prompt chunks that overlap the pipeline stages, adapted to every family with stages, to any number of cards and to drafters and images; page-locked staging of session saves and the restore into a full pool |

## Pull requests to Neroued/ninfer ported here

| PR | Contribution | Author |
| --- | --- | --- |
| #54 | the exception that terminates the process is named | Aleksandr Iakimov |
| #97, #297 | incremental native compilation in container builds; layout state survives an overflow | Duncan Betts |
| #162, #163 | llama.cpp model metadata on `/v1/models`; timings during prompt progress | Héctor Ramón Jiménez |
| #197 | `ignore_eos` documented and pinned in the schema test | Thireus |
| #199, #221, #264, #268, #273, #286-#290 | sparse-MoE Q4 quads, MTP topology classes, the NVFP4 SwiGLU tail tile, the gated small-T attention epilogue, NVFP4 expert banks and the `qwen3_6_35b_a3b_nvfp4` recipe | Mykhailo Dementii |
| #282 | GGUF as a conversion source | giveen |
| #284 | the `qwen3_8_27b_q6` recipe | bingchengcc |
| #294 | structured output through xgrammar | Andrey Shvartsman |
| #295 | `reasoning.summary` and encrypted reasoning content | Mac |
| #299 | a repeated tool-call parameter keeps its last value | adubkov |
| #300 | the agent-harness XML tool-call forms | pkochubey, Ian Ranson |
| #304, #305, #307 | the speed-of-light estimator, fused attention RMSNorm with NVFP4 quantization, single-pass target log probabilities | Duncan Betts |
| #309 | quoted reasoning closes and tool-call markers | Fedor Suchkov |
| #311 | pipelined Q4/Q5 groups for the attention input | MOVIBALE |
| #316 | Copilot tool shapes and longer tool names | Damian Sromek |

Upstream `master` changes ported here keep their authors: the unified Linear templates, the
two-stage GDN prefill, parallel query tiles, MX FP8 MMA and Minnnn's column-band routing.

## Models and references

- The Ternary Bonsai 2 27B artifact combines PrismML's ternary weights, ProCreations' MTP head and
  DFlash2 adapter, and Qwen's checkpoint, all Apache-2.0.
- The Qwen3.8-Flash-Next artifacts import ISTA-DASLab's GSQ-RCO GGUF releases and Unsloth's MTP
  block, under the Qwen Community License 1.0 of the model.
- Qwen3.8-Flash-Next support was designed against the transformers, vLLM and llama.cpp
  implementations of the model and [Strata](https://github.com/Niko1221/Strata) (MIT, copyright
  2026 Niko1221 and contributors), whose transcription served as a reference for the n-gram
  hash, the expert cache and its measured pitfalls, and whose CPU-computed expert misses led to
  the CPU share. The expert tier that every MoE family with host or disk experts shares
  (`core/expert_tier`: frequency counts, rounds and their measured constants) and the residency map
  of streamed sparse-attention KV (`ops/kv_stream`: block claims and the clock sweep) follow
  Strata's designs.
- The DeepSeek-V4.1-Flash artifacts import ISTA-DASLab's GSQ-RCO IQ1_M GGUF and its Engram table
  GGUF, under the model's MIT license. Its support follows DeepSeek's release code
  (`inference/model.py`, `kernel.py` and `encoding/encoding.py`) and was measured against Strata's
  `strata-dsv41`. The order in which `--draft-experts` keeps the DSpark drafter's experts is
  [Basalt](https://github.com/jesdga95/basalt)'s profile `deepseek41-40x384-dspark.prof` (MIT,
  copyright 2026 Jesús Gulfo).
- The DSpine drafter artifact converts Tencent's
  [Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) (Apache-2.0).
  DSpine support follows Tencent's reference implementation
  ([Tencent/DSpine](https://github.com/Tencent/DSpine), Apache-2.0) and its paper,
  [arXiv 2609.36173](https://arxiv.org/abs/2609.36173).
- The Gemma 4 31B heretic artifact combines coder3101's heretic tune of Google's Gemma 4 31B it
  (made with p-e-w's [Heretic](https://github.com/p-e-w/heretic)) in mradermacher's i1-IQ4_XS GGUF,
  manateelazycat's DFlash drafter and Hikari07jp's DSpark drafter, built on z-lab's
  gemma-4-31B-it-DFlash, all Apache-2.0. The drafters follow z-lab's DFlash drafter
  ([z-lab/dflash](https://github.com/z-lab/dflash)); DSpark adds Hikari07jp's Markov head
  ([hikarioyama/dspark-gemma4-31b](https://github.com/hikarioyama/dspark-gemma4-31b)).
- The SiLU shared by the GPU's GGUF expert kernels and the CPU's expert products evaluates e^x with
  the single-precision polynomial of Stephen L. Moshier's Cephes Math Library.
- llama.cpp's GGUF block kernels are vendored in `third_party/ggml-quants` under their MIT license;
  its `README.ninfer.md` lists NInfer's changes to them.
