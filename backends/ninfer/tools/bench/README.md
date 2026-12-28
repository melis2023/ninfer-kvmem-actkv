# tools/bench

Maintainer orchestration for the public `ninfer_bench` throughput tool, serving corpus/concurrency
runners, and the external Serve TTFT client. Correctness is owned by the affected suites under
[`tests/`](https://iamwavecut.github.io/ninfer-all/tests/).

Use `compare_contexts.py` for the [single-GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#reproduce-the-comparison).
From a checkout with the source revision, run `python3.11 tools/bench/compare_contexts.py`
against a server on port 18431. Use `--url` for another address. Each JSON line records a request,
including the server timings and hashes of the input IDs and output text. Exclude `rep=0` for both
lengths. The client rejects duplicate 32-token spans and any prefix cache hit.

## Interleaved A/B between two builds

`run_interleaved_ab.py` compares two executables by alternating them **inside** each repetition.
Use it for any before/after claim. A power-capped card drifts 3-5% between processes as it heats
and the cap clamps, which is larger than most effects worth measuring, so "all of arm A, then all
of arm B" cannot separate a real change from the ramp: two earlier comparisons came out with
opposite-signed drift on code paths that had not changed.

```bash
python tools/bench/run_interleaved_ab.py \
    --arm-a build-ninja/apps/ninfer.exe \
    --arm-b build-ninja/apps/ninfer-newtile.exe \
    --reps 6 \
    --config 'k6:{exe} models/qwen3_8_27b_dflash2.ninfer --prompt "..." --max-new 256 --greedy --spec dflash2 --draft-tokens 6' \
    --control 'k4:{exe} models/qwen3_8_27b_dflash2.ninfer --prompt "..." --max-new 256 --greedy --spec dflash2 --draft-tokens 4'
```

It reports the **paired median** -- the median of per-repetition ratios -- and how many pairs came
out positive. That is deliberately not the ratio of the two medians: on a power-capped RTX 3090 the
two statistics disagreed by more than the effects being measured.

`--control` names a configuration whose code path is **identical in both arms**, so any ratio it
shows is pure drift; the tool divides it out per repetition and prints a `normalised` column. In the
GDN-tile comparison that control is what made the result readable, because draft counts 4 and 5
stay on an unchanged route.

Two things it refuses rather than lets you get wrong:

- **both arms must sit in the same directory**, in practice `build-ninja/apps/` under different
  names. An executable copied elsewhere fails DLL resolution on Windows, exits 127 and writes an
  empty log, which reads exactly like a model-loading failure.
- a `--config` with no `{exe}` placeholder, which would run the same binary twice.

`--metric-regex` selects what to compare; it defaults to the CLI's `decode speed ... tok/s` summary
line and needs changing for `ninfer_bench`, which prints CSV. A run where any sample produced no
number exits 1, because a comparison with a hole in it is not a comparison.

## External Serve TTFT

[`ttft/README.md`](https://iamwavecut.github.io/ninfer-all/tools/bench/ttft/) defines the black-box latency benchmark. The measurement runner
uses frozen text/media requests and public streaming protocols without calling Engine. A separate
controller manages the fixed Qwen3.8-27B NVFP4/FP8 Serve profiles and fresh-process isolation.

```bash
python3 tools/bench/run_serve_ttft_campaign.py --campaign resource --samples 5
```

The controller chooses the profile, starts and stops Serve for every sample, runs the external
client, stages the NVFP4 artifact once in `/dev/shm`, stores raw/progress/Serve artifacts below
`profiles/bench/ttft/`, records structured per-request Serve diagnostics, and writes Markdown,
JSON, and CSV summaries. The case catalog, exact profiles, TTFT boundary, and fixture qualification
are documented in the dedicated README.

## Agent rotation (context-cache retention)

`run_agent_rotation.py` drives an already-running `ninfer-serve` with N independent agent
conversations visited round-robin, each growing by one long user turn per visit until it reaches
`--target-tokens`. With more agents than `--max-concurrency`, most visits must restore their
conversation from the Host tier or re-prefill it, and every `--edit-every`th visit rewrites the user
turn two back, which only a long anchor below the edit can serve. The client reports TTFT from the
stream and the weighted cache hit rate from the usage `cached_tokens`, split by first, append and
edit visits; run the server with `--request-log-jsonl` for the reuse path and transfers.

```bash
python3 tools/bench/run_agent_rotation.py --agents 4 --target-tokens 200000 \
    --out profiles/bench/agent-rotation/run.jsonl
```

## Dexter step latency

`run_dexter_latency.py` measures a [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) server as its client sees it,
from the observation that asks to the actions: back to back and at the client's own pace, over new
screens, a moving cursor and a still screen. It drives `ninfer-serve` and the release's
`dexter-server` alike; `--post` takes the synchronous `POST /v1/step` of `ninfer-serve`. It needs
`websockets` and `msgpack`, and a folder of screenshots as JPEG files:

```bash
python3 tools/bench/run_dexter_latency.py --url ws://127.0.0.1:8765/ws --frames screens
```

## Corpus baker

`ninfer_bench` benchmarks prefill at an exact length by slicing the first `P` token ids of a
committed corpus, so the corpus must be real, in-distribution text (not random tokens) and at
least as long as the largest prefill you want to run. `make_bench_corpus.py` bakes that corpus
offline with a local Hugging Face Qwen3.6 tokenizer.

Outputs (committed):

```text
bench/fixtures/bench_corpus.ids            whitespace-separated decimal token ids (exactly --tokens)
bench/fixtures/bench_corpus.manifest.json  tokenizer id, token count, and source description
```

Content sources:

- Built-in curated multi-domain prose (Chinese / English / code / math) — the default. It is
  encoded WITHOUT the chat template or special tokens, then tiled (paragraphs rotated each cycle)
  and truncated to exactly `--tokens`. Repetition only fills length; because prefill/decode
  throughput is token-count / bandwidth bound, it does not bias the numbers.
- `--source-text <file>` (repeatable) — tokenize your own long meaningful text instead, e.g. a
  downloaded public-domain book or a concatenated document set, for genuinely diverse very long
  content. The committed default is `~64k` tokens; raise `--tokens` and/or pass `--source-text`
  for more.

The binary slices `[0:P]`; the manifest is provenance only.

## Requirements

Install the tokenizer dependencies into the active Python environment:

```bash
pip install -r tools/bench/requirements.txt
```

The tokenizer is loaded locally only; the tool never downloads from the network. Pass
`--tokenizer-path` or set `NINFER_TOKENIZER_PATH`.

## Regenerate / check

```bash
# Regenerate the committed corpus from the built-in bank (default 65536 tokens).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.6-27B/tokenizer \
  --tokens 65536

# Bake from your own downloaded/assembled text instead (kept local; not committed).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.6-27B/tokenizer \
  --tokens 131072 --source-text /path/to/book.txt

# Check that the committed .ids and its descriptive manifest agree; no tokenizer or source needed.
python3 tools/bench/make_bench_corpus.py --check
```

`--tokens` is the exact committed corpus size and the ceiling on prefill length; increase it (and
optionally use `--source-text`) to benchmark longer prefills, memory permitting.

## NInfer performance matrix

`run_ninfer_bench_matrix.py` runs the layered public-Engine `ninfer_bench` matrix against the native
`.ninfer` artifact and stores its local reports under `profiles/bench/`. Its defaults are:

```text
artifact: out/qwen3_6_27b.ninfer
binary:   build/bench/ninfer_bench
corpus:   bench/fixtures/bench_corpus.ids
```

The matrix treats MTP `k=3` with the optimized proposal head as the primary path, keeps `k=0` and
`k=5` as controls, and sweeps `k=0..5` on representative context-decode cases. Decode-bearing cases
cover CUDA Graph and eager execution; prefill-only cases vary prompt length and prefill chunk.

```bash
# Configure the benchmark targets once; they are off in the default public build.
cmake -S . -B build -DNINFER_BUILD_BENCHMARKS=ON

# Inspect commands without running the model.
python3 tools/bench/run_ninfer_bench_matrix.py --preset core --dry-run

# Main run. Builds build/bench/ninfer_bench first, then writes JSON and summary.csv.
python3 tools/bench/run_ninfer_bench_matrix.py --preset core

# Longer run that adds 32k/64k prompt and context-decode points.
python3 tools/bench/run_ninfer_bench_matrix.py --preset full

# Run only the MTP draft-window sweep.
python3 tools/bench/run_ninfer_bench_matrix.py --preset full --suite mtp_sweep
```

Default outputs:

```text
profiles/bench/ninfer-<preset>-<timestamp>/
  commands.sh
  manifest.json
  json/<suite>/<case>.json
  logs/<suite>.<case>.stderr.txt
  summary.csv
  summary.json
```

Use `--resume` to skip completed JSON reports in an existing `--output-dir`, and `--preset smoke`
for a minimal script/runner check. `--no-build` uses the binary supplied by `--bench` without
building it.

Each raw report must be `ninfer_bench_report` schema v18. The flattened summary and schema-v5 matrix
manifest carry native facts from the report: architecture, public name, actual formats, prefill signature, artifact,
load/read/upload/staging values, Engine memory arenas including the non-additive Vision layout
inside the unified workspace and CUDA Graph allowance, per-test planned logical and
allocator-observed workspace peaks, KV capacity and
payload, configured proposal head and graph mode, phase timings and throughput, and speculative
rounds/drafts/acceptance/fallbacks. Ngram width, minimum match and its separate
round/draft/accept counters are preserved when present in the current report.
The matrix manifest is descriptive and records the commands and
selected local inputs; it does not make repository state part of report validity.

## Serving corpus benchmark

The [serving corpus methodology](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html) owns workload definitions,
metric boundaries, aggregation and comparison rules. This section describes runner usage and output
files.

`run_serve_corpus.py` accepts explicit `--artifact LABEL=PATH` entries. Labels identify report groups;
the selected artifact supplies the architecture, public name and weight bindings.
Omitting `--mode` selects MTP0 and MTP3; repeat `--mode` to select a subset. Use `dflash7` for
Qwen3.6-35B-A3B DFlash K=7 and `dflash2_7` for Qwen3.8-27B DFlash2 K=7, with companion weights
in the selected artifact. `--sampling greedy` selects exact argmax; the default is stochastic.
Run commands with a selected Python 3.11 interpreter.
Both serving runners accept every `ninfer-serve --kv-dtype` value (`bf16`, `int8`, `fp8`, `rk8v4`,
`rk4v4`, `rk4v4-e8`, `rk2v4-e8`, `nvfp4`, `k8v4`, `bf16p`, `sk4v4`, `sk4v2`, `sk2v2`; default
`int8`). Specify it explicitly when
recording a run; the launcher profiles choose `rk4v4` or `int8`. The runner verifies the loaded KV representation and records the selection in
its results. A serial run cannot resume records collected with a different KV dtype.

The serial runner writes `run.jsonl`, `summary.csv`, `summary.md`, and per-server logs under
`server/`. JSONL contains the completed requests and responses; CSV/Markdown contain fixture and
category summaries. The output directory is supplied explicitly with `--output`.

Its schema-v8 result and flattened summaries retain the KV dtype, actual `prefill_signature`, request Host
exposure, and decode Host/Device-wait time per round received from the schema-v30 serving records.
Request exposure is a latency distribution value and is never summed across concurrent requests;
worker aggregation uses the serving `throughput.host_work` interval deltas. The stochastic route pins its complete
temperature/top-p/top-k/min-p/presence/frequency profile explicitly, so model-default changes do
not alter the measurement method.

## Reference measurements (`refbench.py`)

`refbench.py` drives one running `ninfer-serve` through the suites behind
[the September 2026 reference tables](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html): idle device
memory, short chat (five 512-token answers), cold documents of given depths with a ~400-word
answer (`--depth-question long`), needles at 33/66/90 % of a document, and concurrent requests.
Documents are cut by tokens from text files under `--corpus-dir`:

```bash
python3 tools/bench/refbench.py --base-url http://127.0.0.1:8080 --model bonsai2-27b \
  --out results/bonsai-rk8v4 --tokenizer tokenizer.json \
  --corpus-dir eval/corpora/perplexity-1m/data/pg19,eval/corpora/perplexity-1m/data/wikitext \
  --suites idle,warmup,accept,depth,niah --depths 1024,32768,131072,261120 \
  --gen 512 --depth-question long --niah 261120
```

Rows land in `<out>/<suite>.jsonl`; a rerun skips the keys already there.

## Request bursts (`serve_load.py`)

`serve_load.py` sends N streaming requests at once to one running `ninfer-serve` for each N of
`--clients` and writes one row per N to `<out>/<profile>.jsonl`. It needs only the standard
library. Every request is greedy with thinking off, starts with a nonce and ignores EOS, so each
answer has exactly `--max-tokens` tokens (`--natural-eos` lets answers end). The profiles:

| `--profile` | Requests |
|---|---|
| `chat` | a short prompt of about 60 tokens |
| `history` | a document of `--prompt-tokens` per client, sent once to warm its session, then again with a question |
| `document` | a new document of `--prompt-tokens` per client and a question |
| `prefix` | one shared system prompt of `--prompt-tokens` and a different short question per client |

Each row holds the burst's total tok/s (generated tokens over its wall time) and `steady_tps`, the
rate while all N streams decode at once (from the latest first token to the earliest last token),
with `round_ms = 1000 N / steady_tps`, the round time t(N) of N rows. It also holds TTFT and
inter-token gaps (p50, p99, maximum), each request's decode rate, finish reasons, prompt and cached
tokens, the device memory peak and the server's `ninfer:` metrics after the burst.

```bash
python3 tools/bench/serve_load.py --base-url http://127.0.0.1:8080 --out results/c64 \
  --profile chat --clients 1,2,4,8,16,32,64 --max-tokens 512
python3 tools/bench/serve_load.py --out results/c64 --profile prefix --clients 64 \
  --prompt-tokens 2048 --max-tokens 32 --corpus eval/corpora/perplexity-1m/data/wikitext/00.txt
```

A server needs `--max-pending-requests` of at least N minus `--max-concurrency` to queue the whole
burst instead of answering HTTP 429.

## Chat decode A/B (`run_chat_decode.py`)

Decode rate on a chat prompt set through `ninfer-serve`'s OpenAI Chat Completions endpoint,
reported as `concurrency x 1000 / mean TPOT` from the server's own request log -- the metric
`vllm bench serve` prints, so results can be read against stacks that publish it. `output
throughput` (generated tokens / wall clock) is printed alongside and includes prefill and the tail.

Arms are interleaved, in order on even passes and reversed on odd, because between-process spread
on one RTX 3090 is 3-5%; always A/B two binaries inside one sitting rather than across sessions.
Each arm may drop or add server flags, so one binary can be compared against itself under different
options.

```bash
python3 tools/bench/run_chat_decode.py \
  --model models/qwen3_8_27b.ninfer --prompts prompts_real.jsonl \
  --concurrency 1 --reps 2 --out profiles/bench/chat-decode \
  --arm base=/path/to/baseline/ninfer-serve --arm new=./build/apps/ninfer-serve
```

The prompt file is one JSON object per line with a `prompt` string; the RTX 3090 chat measurements
used the eight thinking-off prompts of syv-ai/qwen38-27b-rtx3090's `bench/prompts_real.jsonl`, which
is that project's file and is not vendored here.

The server drafts with `--spec mtp --draft-tokens 3 --lm-head-draft`. For a model of another family
give its options after `--`, which replace these: `-- --spec dflash2 --draft-tokens 7`, or `--` alone
for the server's own choice.

## Concurrent serving benchmark

`run_serve_concurrency.py` selects `--suite decode-saturation` or `--suite corpus-makespan`.
Their distinct time boundaries and workload dispatch are defined in the
[serving corpus methodology](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#workloads-and-measurement-boundaries).
Repeat `--concurrency` to select C points; each point starts a fresh server. The point report
records the actual Engine configuration, automatic KV capacity, shuffle seed where applicable,
dispatch method, and per-request positions.

Schema-v4 outputs include `points/*.json`, `server/*.jsonl`, and combined `summary.json`, `summary.csv`, and
`summary.md`. C=1 corpus runs also write complete responses in `corpus/<point>/results.jsonl` and
per-request phase summaries in that directory.

```bash
python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_6_27b=out/qwen3_6_27b_nvfp4.ninfer \
  --kv-dtype int8 \
  --mode mtp3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 \
  --decode-tokens 8192 \
  --output profiles/bench/concurrent-decode

python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_6_27b=out/qwen3_6_27b_nvfp4.ninfer \
  --kv-dtype int8 \
  --mode mtp3 --suite corpus-makespan \
  --concurrency 1 --concurrency 2 \
  --output profiles/bench/concurrent-corpus
```

Use `--kv-capacity auto` when the fixed corpus needs more shared KV than the default 262,144-token
pool, or when the device cannot hold that pool beside the weights. A point is intentionally not
resumable: combining fragments from separate server processes would not preserve either a steady
interval or one continuous makespan. `--serve-arg` appends one token to every point's server
command; repeat it for a flag and its value, for example
`--serve-arg=--ngram-draft-tokens --serve-arg=0` to measure without n-gram drafting, which is on
by default beside a drafter.

Steady decode tok/s is rounds per second times accepted tokens per round, and acceptance depends on
the sampled text: two builds sample different text from the same seeds, so one seed set can differ
by several percent in acceptance alone. `--seed-set N` selects another set of saturation seeds (set
0 is the default); compare builds on the decode rounds per second of the same point, or
average several seed sets. Run the builds under comparison back to back and alternate their order:
the same build measured hours apart drifted by 2-3 % on the RTX 5090 used for this suite.

After the last request of a point completes, the runner waits for the throughput record that covers
its final stats interval before stopping the server, because a server ended by `terminate()` on
Windows cannot flush that interval on shutdown.
