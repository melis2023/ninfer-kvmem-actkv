# Flash-Next n-gram tables

Select a table, change its row format or run without it.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## The n-gram rows

A pass reads the 16 rows each of its tokens addresses (1,440 bytes a token in IQ4_NL) as soon as it
has hashed them, `--ngram-io-depth` reads at once, and uploads them just before the PLE layer
(block 1): the GPU embeds the tokens and runs block 0 while the rows are read, and waits only if
the read takes longer. A prompt span reads the rows of all its chunks in one batch the same way,
while every chunk passes block 0. `--ngram-io` chooses how the file is read. `buffered` (the default) goes
through the OS page cache, which then keeps a 4 KiB page for each row it read; `direct` bypasses the
OS page cache, so every row-cache miss reads from the drive; `mmap` copies the rows out
of a read-only mapping of the file. A row the pass addresses several times (a repeated n-gram) is
read once and copied to its other places (`--ngram-dedupe off` reads every place); the pass then
reads its rows in file order. On an RTX 4090 with the Coder IQ1_M release's experts in host memory,
the table dropped from the page cache before each server started and four rounds, a 29,613-token
prompt read 28.8 MiB of rows instead of 40.7 MiB in 29% fewer read calls, an image's prompt 0.1 MiB
instead of 0.6 MiB in 87% fewer, and prompts of 92 to 29,615 tokens prefilled 0.2 to 2.1% faster
than with `--ngram-dedupe off`, within the spread of the rounds.

On Linux an engine with `--ngram-residency disk` and buffered reads also reads the whole table once
into the OS page cache, after it has loaded, on a thread of its own at idle I/O priority, so that
the first requests do not wait for the drive. It does so where the host then still has 8 GiB of
memory available beside the table, and not with disk experts, whose reads need the page cache. The
pages stay the OS's to reclaim. DeepSeek-V4.1 and Hy4-Flash warm their Engram tables the same way.
On Qwen4-35B-A3B a cold page cache cost 6-7% of the decode speed.

Until that read ends, prompts run at the drive's speed for small random reads. On an RTX 5090 D (575
W, 62 GB of RAM, NVMe at about 22,000 reads a second), Qwen4-35B-A3B UD-IQ4_XS with the table's
10.7 GiB dropped from the page cache had 17% of it back when the server became ready and all of it 30
seconds later. Its first prompt of 23,000 tokens ran at 1,479 tok/s, the second at 15,711 and the
later ones at 18,000 to 18,230. With `--ngram-io direct`, which never fills the page cache, the first
ran at 1,398 and the later ones at about 10,000. Loading the weights on a host with little free
memory can evict a table that was cached before the start. `--ngram-residency ram` reads the table
before the server becomes ready.

`disk` keeps recently read rows in a four-way CLOCK cache. `--ngram-ram-mib` bounds its
allocation including row tags and CLOCK state, independent of the table's size. The cache is off
by default. For example, `--ngram-ram-mib 4096` enables a 4 GiB budget. For tables with up to
4,294,967,295 rows, each tag holds both the row key and a storage index. New entries fill adjacent
storage, and replacements reuse the evicted entry's space. Larger tables use the full tag for the
row key and keep each entry at its slot. Both layouts use the same budget and replacement policy.

The index and rows use demand-paged memory. Linux avoids huge pages here so a single short row
does not fault 2 MiB. RSS depends on the pages touched. Buffered and mapped reads can also use the
OS page cache. Failed batches admit no rows.

Once a prompt step (a chunk, or a span) has read its own rows, it hints the rows of the
Engine's next step, which are then read while the GPU runs this one. MTP hints its anchor
and both highest-logit candidates at each draft step. An auxiliary CUDA stream copies each
step's two tokens and hashes private contexts while later draft steps run. Verification also
hints both candidates after each actual verified prefix; predictions do not change the next
column's context. Linux buffered/mapped readers
issue `POSIX_FADV_WILLNEED`; Windows mapped readers use `PrefetchVirtualMemory`. These are advisory
reads, with duplicate rows and shared pages coalesced. A worker thread issues a batch of more than
256 page ranges and drops a batch that arrives while it still issues the previous one. Direct I/O
and Windows buffered I/O start one bounded speculative batch in separate staging; busy workers
skip extra hints. Only complete successful
batches can supply demand reads, and hints alone admit no rows into the persistent cache.

Buffered/direct row misses use a bounded OS queue: io_uring on Linux and overlapped reads with
IOCP on Windows. One worker drives the queue while device execution continues; direct reads use
at most `--ngram-io-depth` aligned bounce buffers. A failed batch drains its outstanding reads
before returning and admits no rows to the cache. If Linux disables io_uring, the reader uses
positioned-read workers; a buffered batch of at most 1,024 rows then first reads, on the engine
thread, the rows the page cache holds (`RWF_NOWAIT`, or `mincore` over a mapping of the file where
the file system refuses that flag, as overlayfs does), and wakes only as many workers as rows
remain. On an RTX 4090 host in a container without io_uring, the 64 rows of a decode verification
took 3.6 ms per round across 64 woken workers; read on the engine thread, the GPU's idle time
before a verification fell from 2.4 ms to 0.8 ms a round.

On Linux, the `mmap` reader checks all segment lengths before each batch that needs file data. A short segment
fails the batch before any of its rows enter the cache. Keep the files unchanged while the
engine runs. Truncation during a mapped copy or a storage fault can still terminate the process.
Bulk RAM and hot-row loads use their own parallel reads.
The Windows reader paths have not been run.

On a serving workload with one RTX 3090, the table's pages evicted before the first request, the
PLE layer waited 0 to 4 microseconds per request for its rows with buffered or direct reads. The
row cache stays off by default: with a 4 GiB cache the first requests took 10-11% longer, and
repeated requests that hit every row generated no faster.

`--ngram-residency ram` reads the whole table into RAM at startup (2 MiB pages where Linux offers
them), and `ram-hot` reads only the rows a hot-row profile ranks most used, as many as
`--ngram-ram-mib` holds beside their index (a bit per table row, 40 MiB), and reads the rest from
the file as `disk` does. Rows that exceed the memory the host, or the container's limit, has
available are refused before any is read. A row depends on its token and the two before it and nothing else, so a
profile is counted from text alone, without running the model:

The selected table artifact may carry a profile in `ngram.resources.hot_profile`.
`ram-hot` uses it when `--ngram-hot-profile` is absent; an explicit file overrides it.
An external table supplies its own profile, and a table with no embedded profile still needs
the explicit file. Other residencies leave the resource unread. Conversion embeds a checkpoint's
`ngram.hot` file when present, or the file selected by `--resource ngram.hot=PATH`; the hash,
row bounds and uniqueness must match. This does not change the table digest or its row bytes.

Chat JSONL documents use the artifact's Frontend, including tool definitions, tool calls and the
assistant generation prompt. Set `"enable_thinking": false` or `true` per document when the corpus
uses a fixed thinking mode; without it the chat template chooses its default. Invalid messages
are rejected rather than omitted from the profile.

```bash
# Count the rows a corpus addresses: UTF-8 files, or .jsonl with a "text" or chat "messages" per line.
./build/apps/ninfer-ngram-profile models/flash-next-q2_0.ninfer --out models/flash-next.hot \
  corpus/*.jsonl
# The share of a held-out corpus's row reads the profile's leading rows serve, per RAM budget.
./build/apps/ninfer-ngram-profile models/flash-next-q2_0.ninfer --evaluate models/flash-next.hot \
  heldout/*.jsonl
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --ngram-residency ram-hot --ngram-hot-profile models/flash-next.hot --ngram-ram-mib 4096
```

`--ngram-lock` keeps the resident rows in physical memory. `/stats` reports the rows the passes
read, how many RAM served, the read latency and the time the PLE layer waited
([Stats](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log)), and `ninfer` prints them after its answer.

The published table carries a broad hot-row profile: 26,223,284 ranked rows counted from
3,711,509 tokens sampled with equal per-group ceilings from four Common Corpus shards (prose, web,
press, science) and one github-code-clean shard. On 1,103,918 held-out tokens of the same sources
the leading rows serve this share of row reads per RAM budget:

| RAM budget, MiB | 256 | 512 | 1,024 | 2,048 | 4,096 and more |
|---|---:|---:|---:|---:|---:|
| Held-out row hits | 33.8% | 38.5% | 42.9% | 48.5% | 49.6% |

Across the 239 language and domain groups with at least 2,048 held-out tokens the hit rate at 4 GiB
runs from 20.5% to 95.5% (median 49.4%); Japanese books have the lowest coverage. Hits measure row
reuse, not speed or quality. Edge0's FP8 table carries the same profile, since one hash addresses
both tables' rows.

### Reads from RAM

With `--ngram-residency ram`, the reader copies rows in request order. It asks the
CPU to fetch the cache lines of the row 12 places ahead when available. This
applies to PLE and [DeepSeek Engram](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table).
It needs no extra table or change to the row format. Disk and hot-row residency
use their own lookup paths.

Median nanoseconds per row for the previous reader → direct copies with prefetch.
On Linux, one thread on an AMD EPYC 9654 read 524,288 random IDs from 4,194,304
synthetic rows per sample. Four samples per configuration, two per process in
A B B A order, GCC with `-O3`. These measure the reader alone, including
submission and completion. There is no model inference in the interval.

| Bytes per row | 1 row | 8 | 16 | 64 | 512 | 32,768 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 198.3 → 195.6 | 38.5 → 37.8 | 30.0 → 23.1 | 22.2 → 13.6 | 20.3 → 11.0 | 20.3 → 10.7 |
| 136 | 214.1 → 210.7 | 53.1 → 47.4 | 41.4 → 32.1 | 33.3 → 20.7 | 31.6 → 16.8 | 31.5 → 16.5 |
| 144 | 214.3 → 212.2 | 51.9 → 47.5 | 39.6 → 32.1 | 32.2 → 20.8 | 30.7 → 16.8 | 30.9 → 16.6 |
| 256 | 211.9 → 210.6 | 51.5 → 48.0 | 41.0 → 33.7 | 33.7 → 23.2 | 32.0 → 19.3 | 32.6 → 20.6 |

At one and eight rows some ranges overlap. These batches use direct copies
without prefetch. At 16 or more rows each sample took less time than the fastest
old sample for that size. The test table fits in RAM and is smaller than the
published tables. The measurements do not establish an end-to-end speedup.

## Which table to use

By default the rows are read from the table's file, so a larger table takes disk space: no GPU memory,
and of RAM only the OS page cache, which the system takes back when it needs it. Use the most precise
table published for the model. The smaller tables are not recommended; use one only when disk space is
short.

| Model | Recommended | Only when disk space is short |
|---|---|---|
| Qwen3.8-Flash-Next | FP8, 48.38 GiB | IQ4_NL, 26.92 GiB, the table ISTA-DASLab evaluated its builds with: 0.27% ± 0.39% higher perplexity with GSQ-RCO Q2_0 |
| [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html) | FP8, 48.38 GiB | IQ4_NL, 26.92 GiB: 0.60% to 1.15% higher perplexity |
| [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) | BF16, 38.15 GiB | Q8_0, 20.27 GiB; IQ4_NL, 10.73 GiB, as a last resort. [Use BF16 with GSQ-RCO](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality). |
| [DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table) | IQ4_NL, 103.32 GiB | none: the engine reads no other row format for it |
| [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html) | Q8_0 rows | IQ4_NL or Q4_0 rows |

`--ngram-residency ram` is the exception: it holds the whole table in RAM, so there the table must also
fit in RAM.

## Another table of the same shape

A model reads any n-gram table artifact of its hash constants, row count and row width, in any row
format the runtime decodes (IQ4_NL, Q8_0, FP8 with an FP16 row scale, BF16): the table its `ngram`
component names, or another one. The engine checks the table's shape against the model's
configuration, not its values; for another table it warns at startup with both tables' formats and
digests. A table of the same shape with other values starts too and degrades the output, as a wrong
table would.

Flash-Next's IQ4_NL table and [Edge0's](https://iamwavecut.github.io/ninfer-all/docs/edge0.html) FP8 table are two quantizations of one BF16
table, so each model family reads either. Over three of the HF checkpoint's 128 BF16 table shards
(7.5 million rows at the start, the middle and the end of the table, the 90 zero pad rows left out),
every IQ4_NL row has a cosine of at least 0.9939 with its FP8 row and of at least 0.9945 with its
BF16 row; each BF16 row against the next, unrelated one has a median cosine of 0.02 to 0.04, none
of the 7.5 million pairs reaching 0.9.

On one A40 (the CUDA 12.8 `sm_86` build, November 13, 2026), the first 40 KB of `wikitext/00.txt`
with INT8 KV and device experts, the GSQ-RCO Q2_0 release scores 2.542153 with its IQ4_NL table and
2.531971 (0.40% lower) with Edge0's 48.38 GiB FP8 table; Edge0's figures are in
[its guide](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#with-flash-nexts-table). Q2_0's greedy answer to the sky prompt keeps its
content and changes its wording with the FP8 table; it decodes at 87.6 and 87.5 tokens per second.
Over 257,985 tokens (the first file of each domain of the `perplexity-1m` corpus, disjoint windows of
4,096, BF16 KV, host experts, one RTX 3090, December 7, 2026) it scores 4.360862 with the FP8 table and
4.372606 with the IQ4_NL table: 0.27% ± 0.39% higher (95% interval over 63 windows), not resolved.

## Q8PLE tables

`qwen3_8_flash_next_gguf` accepts a GGUF containing Q8_0
`per_layer_token_embd.weight` as `--source ngram=PATH`. Its five 32-value blocks per
row stay byte-for-byte Q8_0: 170 bytes per row, including the five FP16 scales.
The 320,001,536-row table occupies 54,400,261,120 payload bytes. Conversion records
the SHA-256 of those bytes; it neither requantizes the table nor changes the text
weights, drafter or KV settings. As with IQ4_NL, `--components ngram` writes a
separate table and `--components text,ngram` embeds it in the model.

```bash
python3.11 -m tools.convert --model /models/flash-next-config \
  --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=/models/ple-q8.gguf --device cpu --out /models/ple-q8.ninfer
```

The runtime reads the stored signed codes and FP16 scales, rounding each decoded
value once to the BF16 embedding. The existing disk, RAM and hot-row placements
use the selected table's row size. Supplying an external Q8PLE table to a model
converted against IQ4_NL retains the usual format/digest notice described above.

## Without the n-gram table

The model was trained with its n-gram embedding, so the engine refuses a model whose table it
cannot find. `--no-ngram-table` starts it anyway, without the PLE injection (exactly what an
all-zero table gives), and warns at startup: this is a non-standard, experimental mode with no
practical use. On the Q2_0 release it nearly doubles WikiText-2 perplexity, 2.66 to 5.01 over the
fourteen windows of the comparison below; short factual answers survive, but nothing measured
improves.

## Import a Qwen4 PLE table

Use an upstream NInfer v3 artifact with one PLE layer and a local model that supplies the
matching `ngram` descriptor. The importer checks the hash controls, width and row count.
It needs Python 3.11 and NumPy. Use a new destination file.

```bash
python3.11 -m tools.artifact.import_table upstream.ninfer --model model.ninfer table-v4.ninfer
python3.11 -m tools.artifact.pack verify table-v4.ninfer
```

The importer preserves dense BF16 words. For paged Q8 it moves each FP16 scale before
its 32 codes to form Q8_0 blocks. For paged NF4 it keeps the codes and scales. An NF4 row
stores two codes per byte, low nibble first, then one E4M3FN scale per 16 values. Its
`ngram/table` binding holds these bytes in little-endian uint16 words. The companion
`ngram/nf4_lut` binding holds 127 × 16 BF16 words per equal-size shard. It accounts for
the shard divisor with one round to nearest, ties to even. The table digest covers the
dense encoded rows followed by the lookup tables.

The disk and RAM caches hold packed rows. The CPU expands selected NF4 rows in the staging
buffer before upload. This adds CPU work. Pass `--expand-nf4` at import to store the BF16
words directly. Both variants use 4 KiB pages. This import covers table storage only.
The model itself must use a supported NInfer-all recipe.
