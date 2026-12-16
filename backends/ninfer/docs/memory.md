# Memory and CPU settings

Size the context, select CPU sockets and diagnose stalled work.

[Return to NInfer CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html)

## CUDA synchronization

`NINFER_CUDA_SYNC` selects the CUDA device synchronization schedule at startup for both the CLI
and HTTP server, on every device the Engine uses. When unset, CUDA's own default applies (`auto`), a
heuristic that spins while the host has more cores than active CUDA contexts. `spin` always
spins, trading one busy core for the lowest synchronization latency. Use `blocking` to let the
waiting thread sleep; the decode performance cost depends on the host. `yield` yields the CPU
while waiting.

```bash
NINFER_CUDA_SYNC=blocking ./build/apps/ninfer models/qwen3_8_27b.ninfer --prompt "Hello"
```

The Engine-ready log reports the selected mode and the driver model (native Linux, WSL2, or WDDM
with whether Windows' hardware-accelerated GPU scheduling is on). Empty or unrecognized values, or failure to apply
the schedule, fail startup. This controls device scheduling (including stream synchronization);
it does not override individual CUDA event creation flags.

## Hosts with several CPU sockets

On Linux the Engine runs on the CPUs of the GPU's socket: the thread that loads the model moves
there before CUDA starts, its other threads inherit the mask, and the host memory they touch first
(streamed KV, host experts, snapshots, staging) comes from that socket's NUMA nodes while they have
free pages. The log names the node and the number of CPUs:

```text
CPUs: the Engine's threads run on the 64 CPUs of the GPU's socket (NUMA node 0)
```

The CPUs that `taskset`, `numactl` or a container's cpuset chose stay as chosen: the Engine moves
only when the process may run on every CPU of the GPU's socket and on others beside them. It moves
nothing where the kernel names no node for the GPU (a virtual machine, WSL2), where the devices of
`--devices` sit on different sockets, or on Windows, whose scheduler places the threads.

Qwen4-35B-A3B UD-IQ4_XS with INT8 KV, the n-gram table read from its file and the automatic drafts on
two two-socket hosts, one request after another, 2026-12-15. "Other socket" pins the server there
with `taskset`; "left to the kernel" lets it run on all CPUs but one, so the Engine moves nothing:

| Host | Workload | GPU's socket | Left to the kernel | Other socket |
|---|---|---:|---:|---:|
| RTX 4090, EPYC 7452 | `--max-context 262144`, KV streamed, a 24,457-token prompt, tok/s | 10,333-10,375 | 7,134-9,979 | 7,379-7,524 |
| | host experts, 11,600 MiB of device memory, decode after a 3,216-token prompt, tok/s | 260-268 | 249-267 | 213-238 |
| RTX PRO 4500 Blackwell, EPYC 7B13 | the same decode | 296-303 | 217-239 | 256-272 |
| | the same decode after a 24,457-token prompt | 171-176 | 123-135 | 162-166 |

## Device stall watch

A device that stops finishing work raises no CUDA error, so the CLI, the HTTP server and the tools
end the process instead: when a wait of any thread for the device, or a probe the process submits
every 5 s to each device in use, lasts 120 s while no host service answers the device ([Stop the
server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server) shows the messages). `NINFER_DEVICE_STALL_SECONDS` sets that
limit in whole seconds, and `0` turns the waits' watch and the probes off. Below its first line the
message lists every wait in progress (the thread, its seconds, the device and the kind of wait),
each host service of host or disk experts (the sequences its device requested, it prepared and
completed, the device retired and it released, and what it has done for how many seconds: the step
of the request it serves and whether it copies by kernel or with the copy engine), and the driver
model: native Linux, WSL2, or WDDM with whether Windows' hardware-accelerated GPU
scheduling is on. Set the limit under tools that slow the device many times over, such as Nsight
Compute and compute-sanitizer, where one wait can last minutes:

```bash
NINFER_DEVICE_STALL_SECONDS=0 ncu --set full \
  ./build/apps/ninfer models/qwen3_8_27b.ninfer --prompt "Hello"
```

A value that is not a whole number of seconds fails startup.

## Context and memory

The registered model IDs have a native context limit of 262,144 tokens. `--max-context` accepts up
to four times that, 1,048,576 tokens, with plain RoPE or YaRN (`--rope-yarn`) past the native
window. Every family rotates by the exact product of a position and its FP32 frequency, which a
rounded FP32 product misses by up to 0.03 radians at a million positions. What fits depends on the
card, the artifact, the media workload, the output budget and the KV format. The artifact describes
its model configuration and weight representations;
`--kv-dtype` independently selects runtime KV storage, BF16 by default. Nine formats — `bf16`,
`int8`, `fp8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`, `k8v4`, `nvfp4` — are accepted on every
build target, and the tenth, `bf16p`, from sm_75 on: the Blackwell-only `mma.sync...kind::f8f6f4` restriction applies to FP8/NVFP4
*weights and activations*, not to KV storage. Measured size, decode speed and perplexity of seven of
them on an RTX 3090 are in [performance](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#kv-formats-on-qwen38-27b) and the
[configuration calculator](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html).

Flash-Next and Edge0 also accept [`fp16`](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#native-fp16-kv) on every build
target. K/V production stays FP32 until a single FP16 cache store; remaining activations retain
their existing types. Its cache byte footprint equals BF16's, with finer fraction precision and
a narrower finite range. BF16 stays the default. Gemma 4, Flint and Inkling 2 keep F16 caches
under either name. The Qwen3.5 Program's attention reads BF16 keys and values from BF16 projections and refuses
`fp16`. Inkling 2 stores its eight full-attention visits in MXFP8 without `--kv-dtype`
(`mxfp8`, the format its release trained with, 16.5 KiB a token against F16's 32); its `int8`,
`rk8v4` and `rk4v4` quantize the same visits' planes unrotated (the K and V come out of their
convolutions clipped and RMS-normed), 16.5, about 12.75 and 8.75 KiB a token; the sliding visits'
rings stay F16 ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#kv-cache)); `--loop-kv last-full` halves those visits' bytes
in any of them, at a perplexity cost ([shared loop KV](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-loop-kv)). No other family takes `mxfp8`. Flint keeps F16
without `--kv-dtype` and quantizes its 14 full-attention blocks under `int8`, `rk8v4` and `rk4v4`,
14.4, 11.2 and 7.7 KiB a token against F16's 28, `rk4v4` with its keys Hadamard-rotated; the
sliding blocks' rings stay F16 ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache)).

`rk8v4` is the best all-round choice: rotated INT8 keys with a packed signed int4 value plane,
about 23% smaller than INT8 for about 0.082% perplexity, and the flattest decode curve of any
format measured. `nvfp4` buys the most context — 45% smaller than INT8 — at about 13% of decode
speed at a 32K cache depth. `rk4v4` keeps `rk8v4`'s values and stores keys as 4-bit Lloyd-Max
indices: 31% smaller than `rk8v4`, within 3% of `nvfp4`'s size, better perplexity than `nvfp4`
(+0.21% against INT8) and `rk8v4`'s decode speed, so it is the choice when context is the limit.
`rk4v4-e8` has `rk4v4`'s size but snaps each octet of a scaled G64 key group to the nearest E8
lattice point before the codes are clamped to [-8, 7]; the coset bit is not stored, so per-value
error is no better than plain INT4. `rk2v4-e8` stores each 8-dimension key block in two bytes, the
nearest of E8's 240 roots and a byte holding a log-radius and a residual axis: 216 bytes per token
and KV head against 280 for `rk4v4-e8` and 408 for `rk8v4`, the one format that holds 1,048,576
tokens beside Ternary Bonsai 2 on a 24 GB card, at a quality cost (quick-corpus perplexity 5.631 to
5.820 on Bonsai 2, and fewer accepted DFlash2 drafts). `fp8` and `k8v4` are each beaten by `rk8v4`
on size, speed and quality together, so neither has a niche.

`bf16p` keeps every BF16 bit in 23% fewer bytes: a K or V row of 256 values takes 392 bytes instead
of 512, 784 bytes per token and KV head against 1,024, so the answers equal `bf16`'s token for
token. The form is Infernix's: each value keeps its sign and seven fraction bits, and a 4-bit offset
from the row's 14-binade exponent window; up to six exponents outside the window go into an 8-byte
side record. A row that needs more has no packed form: it is stored as NaN, and its request ends as
one with non-finite logits (none did in the runs below). Qwen3.5 models and Qwen3.8-Flash-Next take
it; Gemma 4 (an F16 cache), Volta and `--tensor-attention positions` refuse it, and Flint,
Inkling 2 and DeepSeek-V4.1 keep their own caches. On an RTX PRO 6000 Blackwell Server (2026-11-10, 256 greedy
tokens, two runs each, the same tokens in every pair), Qwen3.8-Flash-Next UD-IQ2_XS with its experts
on the GPU decoded as fast as under `bf16` at a 30,216-token prompt (111.4-113.6 against
110.9-113.4 tok/s) and prefilled 1-4% faster. Ternary Bonsai 2 decoded 12.5% slower at a
6,797-token prompt (121.8 against 139.2 tok/s), 24% slower at 30,216 tokens (91.9 against 120.8)
and 13% slower with MTP (223.5-223.8 against 255.9-257.4), and prefilled up to 18% slower (5.85k
against 7.09-7.16k tok/s at 30,216 tokens): its dense attention kernels decode each packed tile
into shared memory before the tensor-core products, and took 2.1 (prompt) and 2.5 (decode) times
as long per call as with BF16 tiles. On an RTX 4090 the same Bonsai runs decoded 6.7% slower at
6,797 tokens (93.8 against 100.4-100.6 tok/s), 12.6% slower at 30,216 (75.1 against 85.9-86.0) and
3.3% slower with MTP (176.4 against 182.4-182.5), and prefilled 5-14% slower. The prepared prompt
must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size; an explicit capacity, given or following `--max-context`, leaves 64 MiB of
each device free for the kernels CUDA loads on their first launch. `--kv-capacity auto` loads the
selected weights, measures the remaining GPU memory, and directly chooses the largest legal page
capacity for the complete enabled runtime layout. This includes the selected speculative backend,
fixed sequence state, unified workspace, and CUDA Graph allowance, while leaving the default 1 GiB
automatic headroom unallocated. The allowance prices each MTP or DFlash graph class at 24 MiB per 64
text layers on compute 8.6 (RTX 30 series) and 12.0 (RTX 50 series, RTX PRO 6000 Blackwell), from
startup measurements of at most 14.5 MiB a class; other cards keep 64 to 96 MiB a class. Qwen3.8-27B
with `rk8v4` KV on an RTX 3090 holds 250,368 KV tokens instead of 142,464 with DFlash2 5 and four
requests, and 353,536 instead of 328,704 with MTP 3; an RTX 5070 Ti now starts MTP 3 with four
requests at `--max-context 40960`. It does not probe allocations or resize the pool at request time.
The single-request CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.

### KV host tier

`--kv-host-mib N|auto` continues the Qwen3.5 family's KV pool past the device into N MiB of pinned
host memory. The pool's last pages are host memory mapped at the same device addresses, and the
kernels read and write them across the bus in place, so the answers are the ones the all-device
pool gives, byte for byte. `auto` adds the pages that every request needs to reach
`--max-context` (`--kv-capacity` when given), within the host's available memory less 4 GiB, the
hybrid cache's host budget and the media caches. Requests take device pages first: a request runs at
full speed until its context outgrows the device pages, and from then on every decode step reads the
host part across the bus once, and every prompt chunk reads it several times.

Measured with Qwen3.8-27B GSQ-RCO IQ3_S, `--kv-dtype rk8v4 --gdn-state-fp16`, one request,
128 greedy tokens (2026-11-27):

| Card, bus | Pool | Prompt | Of it on the host | Prefill | Decode |
|---|---|---:|---:|---:|---:|
| RTX 3090, PCIe 4.0 x16 | device only, 455,104 tokens | 162,840 | — | 1,138 tok/s | 44.6 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--kv-headroom-mib 7168 --kv-host-mib auto`: 64,000 of 262,144 on the host | 162,840 | 0 | 1,136 tok/s | 44.6 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--kv-headroom-mib 10240 --kv-host-mib auto`: 187,392 of 262,144 on the host | 162,840 | 88,088 | 488 tok/s | 8.6 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | `--kv-host-mib auto`: 145,472 of 262,144 on the host | 97,867 | 0 | 1,954 tok/s | 52.6 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same | 203,563 | 86,891 | 255 tok/s | 11.2 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same with `--spec mtp --draft-tokens 3 --mtp-attention-window 0`: 203,840 on the host | 203,563 | 145,259 | 230 tok/s | 28.1 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same with the default [MTP attention window](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#mtp-attention-window) | 203,563 | 145,259 | 230 tok/s | 29.9 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--spec dflash2 --draft-tokens 5`, device only, 291,072 tokens | 81,528 | — | 1,351 tok/s | 116.8 tok/s |
| RTX 3090, PCIe 4.0 x16 | the same with `--kv-headroom-mib 6144 --kv-host-mib auto`: 186,944 of 262,144 on the host | 81,528 | 6,328 | 1,340 tok/s | 114.2 tok/s |
| RTX 3090, PCIe 4.0 x16 | DFlash2 5, device only | 105,897 | — | 1,279 tok/s | 97.2 tok/s |
| RTX 3090, PCIe 4.0 x16 | DFlash2 5 with the tier | 105,897 | 30,697 | 1,078 tok/s | 61.9 tok/s |

Each 1,000 tokens on the host add about 1.1 ms to a decode step on PCIe 4.0, and about 0.8 ms on
PCIe 5.0 (against an all-device step extrapolated from the 97,867-token row). MTP pays that read
once per round for all the tokens the round verifies: with three drafts the RTX 5070 Ti decodes
2.5 times as fast as without, although its larger Program leaves 58,304 tokens on the device instead
of 116,672.
DFlash2 pays the read once per round: 0.8 ms more a round with 6,328 tokens on the host and 20.3
ms more with 30,697. The answers of the first three RTX 3090 rows are identical, and so are the
answers of each DFlash2 pair. Without the tier the RTX 5070 Ti does not
start this model at `--max-context 131072`. A smaller KV format holds more on the device at full
speed for a quality cost (`rk4v4`, `rk2v4-e8` above); the tier keeps the format's exact values. The
tier runs on one device with the routed experts on the GPU, under a native Linux driver (not Windows
or WSL2), and refuses a DFlash drafter with full-attention layers (Qwen3.6-35B-A3B's), whose
head-major pool has no page tail to place in host memory; MTP and DFlash2 run with it. Vision windows
and the expert cache borrow device pages only.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program workspace, and a separate CUDA Graph driver allowance. With Vision enabled, that one
workspace contains a general execution prefix and a fixed item-output handoff region. Vision encode
may reuse the full backing before producing the output; Text/MTP/decode work remains inside the
general prefix while the handoff is live. The capacity is therefore the maximum legal simultaneous
extent, not the sum of Text, Vision scratch, and Vision output allocations. Text prefill uses
`min(--prefill-chunk,--max-context)`; Vision encodes a prompt's items one at a time, so their sum is
bounded by `--max-context`, and plans Device execution for the registered 16,384-token maximum
single item. Requests perform no
project-owned device allocation or growth. Context-cache capacity controls are intentionally absent
from this one-request interface; the persistent Engine and server routes own cross-request reuse and
optional Host backing.

All weight, sequence, workspace, and graph allocations are released when the Engine is destroyed.
