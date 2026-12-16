# Launch files and downloads

Load a configuration, override its options or fetch weights from the Hub.

[Return to NInfer CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html)

## Launch configuration files

`--config FILE` reads a run's options from a file. `ninfer`, `ninfer-serve`, `ninfer-perplexity`,
`ninfer_bench`, `ninfer-calibrate` and `ninfer-ngram-profile` take it, and the repository's
`configs/` directory holds a file for each [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html).

```ini
; Ternary Bonsai 2 27B on a 24 GB card
model          = models/Ternary-Bonsai-2-27B-ninfer-v3.ninfer
model-id       = bonsai2-27b
max-context    = 262144
kv-capacity    = 262144
kv-dtype       = rk8v4
gdn-state-fp16 = true
spec           = dflash2
draft-tokens   = 5
```

```bash
ninfer-serve --config configs/bonsai2-27b-dflash2.ini
ninfer-serve --config configs/bonsai2-27b-dflash2.ini --max-context 131072 --port 9000
```

INI files use llama.cpp's preset format, which [`--models-preset`](https://iamwavecut.github.io/ninfer-all/docs/routing.html#several-models-router)
also reads:

- Each line is `key = value`. The key is the option without its leading dashes, in any case. The
  value is the text after the first `=`; matching quotes around it are removed.
- `true` is the switch itself (`gdn-state-fp16 = true` is `--gdn-state-fp16`), and `false` is its
  `--no-` form. Every other value, `off`, `0` and `auto` included, is the option's value.
- A repeatable option (`stop`, `lora`, `control-vector`) takes one line per value.
- Blank lines and lines that start with `;` or `#` are comments.
- `model` (or `artifact`) names the artifact; an artifact path on the command line wins.
  `cuda-backend` selects the portable package's CUDA backend. `version` is ignored.
- A file has no `[section]` and no `config` key. `ninfer_bench` names its artifact with `weights`.
- Relative paths start in the directory the program runs in, not in the file's directory.

`--config` also accepts a flat JSON object with the same option names and string, number or boolean
values. Nested objects, arrays, nulls and duplicate keys are rejected; use INI for repeated values.
JSON files follow the same path and override rules:

```json
{"model":"models/model.ninfer","max-concurrency":2,"kv-dtype":"bf16","vision":true}
```

The [Basalt serving converter](https://iamwavecut.github.io/ninfer-all/docs/basalt-conversion.html#serving-json) produces this format and a separate
report for settings that need an explicit cross-engine choice.

`--config` can repeat. The files apply in the order given and the command line applies last, at any
position of `--config` on the command line. A later layer overrides an earlier one by these rules:

- An option replaces every earlier option of the same setting: a value, a repeatable option's whole
  list (one `--stop` on the command line drops every `stop` line of a file), a switch in either
  form, and the other spellings of the setting (`--device` replaces a file's `devices` or `copies`,
  `--full-draft-head` its `lm-head-draft`).
- An option that contradicts an earlier layer's option drops that option: `--spec none` also drops
  a file's `draft-tokens` and `adaptive-mtp`, `--spec mtp` its `draft-model`, `--no-thinking` drops
  `thinking-budget`, and `--no-vision` drops `vision-residency`. The same contradiction inside one
  layer is an error.
- Two choices stay errors across layers: `--device` with `--devices` inside one layer, and in
  `ninfer-serve` a hybrid prefix cache option (`--device-snapshot-slots`, `--cache-taps-per-request`,
  `--cache-tap-ladder`, `--cache-tap-min-gap`) together with an option that selects the checkpoint
  catalog (`--use-original-prefix-caching`, `--no-prefix-reuse`, `--devices` with several devices,
  `--graft`). `--prefix-cache-file` beside such an option is refused at startup, except by the
  families that save their own context caches to it (Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and
  Qwen3.8-Flash-Next).

Every switch of every program also takes a `--no-` form, so the command line can turn off a switch
that a file turns on. `ninfer-serve` records the merged options, with the API key and admin
token redacted, as `arguments` in the request log's `server_start` record. In router mode the router's files and
command line are layers above each model's preset sections.

The container image keeps the files in `/opt/ninfer/configs`. Its working directory is `/models`;
`-w /` makes a file's `models/` paths reach the mounted `/models`:

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 -w / \
  -v "$PWD/models:/models" -v ninfer-cache:/cache \
  ghcr.io/iamwavecut/ninfer-all:cuda13.4 serve --config /opt/ninfer/configs/bonsai2-27b-dflash2.ini
```

The container's address (`NINFER_HOST`, `NINFER_PORT`) is the first layer, so a file's or the command
line's `host` and `port` override it.

## Artifacts from the Hugging Face Hub

`ninfer`, `ninfer-serve`, `ninfer-perplexity` and `ninfer-ngram-profile` also take a Hugging Face
repository where they take the artifact's path, on the command line or as a launch file's `model`,
and the first three where they take a loop adapter (`--loop-adapter`):

```bash
# The repository's one .ninfer file.
./build/apps/ninfer-serve WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all --kv-dtype rk8v4
# A named file, for a repository that holds several.
./build/apps/ninfer WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all:Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer \
  --prompt "Hello"
```

`OWNER/REPO` names the repository's `.ninfer` file and fails, listing them, when it holds several;
`OWNER/REPO:FILE` names one. An argument is a repository only when nothing exists at that path and it
is two names of letters, digits, `-`, `_` and `.`; a missing path that ends in `.ninfer` stays a missing
file.

The program asks the Hub for the repository's `main` revision and runs the file from the Hub's cache,
in the layout `hf download` writes (a renamed repository's old name reaches the new one through the
Hub's redirect and keeps a cache folder of its own): `HF_HUB_CACHE`, else `HF_HOME/hub`, else
`~/.cache/huggingface/hub`, so either tool uses what the other fetched. A file the cache lacks at that
revision is downloaded first over 16 connections in 64 MiB pieces; an interrupted download resumes
from the pieces it finished (the `.pieces` file beside the blob), and the finished file is checked
against the SHA-256 the Hub records for it. A file that fails the check is deleted.

- `HF_TOKEN`, else the token file of `hf auth login` (`HF_TOKEN_PATH`, else `HF_HOME/token`), reaches
  gated and private repositories. The token goes to `huggingface.co` only, not to the storage host
  a download is redirected to.
- `HF_HUB_OFFLINE=1`, or a Hub that cannot be reached, runs the file of the revision the cache
  recorded last.
- Windows without developer mode cannot make links: the file is then moved into the snapshot folder
  itself, as `hf download` does.
- Run one download of a file at a time: two programs downloading the same file at once write the
  same pieces.

`--draft-model`, `--ngram-table`, `--models-dir` and `--models-preset` take paths only.
