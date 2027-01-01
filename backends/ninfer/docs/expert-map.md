# Expert map

`--expert-map FILE` counts every routed expert's cache lookups and CPU-computed token pairs while
the server runs, in a file that another process maps and reads: which experts of which layers a
prompt or a reply uses, whether the device cache hit or missed, and how many token pairs the CPU
computed. `/stats` has the same counts summed over the model. The map changes no result and no
placement.

It needs `--expert-residency host` or `disk` and covers every family that has them: native Qwen MoE
models, Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, Mistral 5, and
[Flash-Next, Qwen4-35B-A3B and Edge0](#flash-next-qwen4-35b-a3b-and-edge0), whose expert caches are
their own.

On Linux, a file in `/dev/shm` stays in memory. On Windows, any local path does: the file is marked
temporary.

## The file

A header of 64 bytes, then `layers` x `experts` x 3 counts of 64 bits. Every number is unsigned and
in the host's byte order.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | `NINFXMAP`; written last, so a file without it is not ready |
| 8 | 4 | version: 1 |
| 12 | 4 | `layers`: the layers with routed experts that this device serves, in the delivery's order |
| 16 | 4 | `experts`: the experts of the widest layer that this device holds |
| 20 | 4 | the server's process ID |
| 24 | 8 | the calls counted |
| 32 | 4 | the device's place in the server's list, from 0 |
| 36 | 28 | reserved, 0 |
| 64 | | counts `[layer][expert][3]` |

The three counts of an expert are:

0. **Cached**: cache lookups served from the device cache.
1. **Missed**: cache lookups that missed the device cache (whether copied to the GPU, computed on
   the CPU, or skipped by `--expert-tail-skip`).
2. **Cpu**: token pairs computed on the CPU, counted separately from cache lookups.

Summed over the files, `Cached` is `hits`, `Cached + Missed` is `routes`, and `Cpu` is `cpu_routes`
of `experts` in `/stats`, prompts included. Where cache lookups are token pairs (the shared delivery
path and native hybrid experts), `Missed - Cpu` is the GPU-served misses for each expert. The counts
start over once, when the engine's own warm-up ends, and then only grow: they include the short
request that the server sends itself before it is ready. For a rate, read twice and subtract. A
reader can see some counts one call newer than others.

Each further device has a file of its own, `FILE.1`, `FILE.2` and so on. With `--tensor-parallel`
its experts count from the first one that device holds. With `--copies`, the copies after the first
add `.copy2`, `.copy3` to the name. A router's models must not share one path: name a file in each
model's own section.

Neither the map nor `/stats` counts the calls of a device that holds all of its experts and so skips
the delivery, as DeepSeek-V4.1 with `--tensor-parallel` may.

## Flash-Next, Qwen4-35B-A3B and Edge0

The map counts cache lookups (`Cached` and `Missed`) where these families' own caches count, and
counts `Cpu` token pairs directly where the CPU computes them. Across all paths, prompts, drafts
and disk experts, the files' sums match `/stats` `experts`: `Cached` equals `hits`, `Cached + Missed`
equals `routes`, and `Cpu` equals `cpu_routes`.

Because `Cpu` is counted separately from cache lookups, `Cpu` can exceed `Missed` on these paths:

- **Host GGUF experts, long prompts**: of the chunks that run through the layers together, `/stats`
  `routes`/`hits` and columns 0 and 1 count the last chunk; column 2 and `cpu_routes` count the CPU
  token pairs computed across every chunk, attributed to each expert that ran.
- **Host GGUF experts, MTP drafts**: draft steps that replay a CUDA Graph add no cache lookups to
  `/stats` `routes`/`hits` or columns 0 and 1; column 2 and `cpu_routes` still count every CPU token
  pair they compute, attributed to the MTP block's experts.
- **Disk experts, and host experts in row-scaled FP8**: cache lookups (columns 0 and 1, `/stats`
  `hits` and `routes`) count one call's distinct need of an expert, however many tokens use it, and
  a prompt that reads whole layers ahead needs every expert of them. Column 2 and `cpu_routes` count
  CPU-computed token pairs.

An expert that `--expert-tail-skip` leaves out counts in `Missed`.
`--expert-cache-mib 0` leaves GGUF host experts no cache to count in, and startup refuses the map
with it. Native host experts count without a cache too.

## Start and stop

Each start makes a new file and a clean stop removes it. A map that a killed server left is
replaced. Any other file at the path stays as it is. When the file cannot be made, the server says
so once and runs without a map. A link at the path is never followed. On Windows a map that a viewer
still has open can be neither replaced nor removed, so it stays after a clean stop.
