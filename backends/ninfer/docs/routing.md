# Model routing and replicas

Route requests to different models or run several copies of one model.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Several models (router)

Started with `--models-dir` or `--models-preset` and no artifact path, the server is a router in
llama.cpp's sense: it serves every model of a catalog at one address, loads each on demand, and
keeps at most `--models-max` loaded at once (default 1, 0 for no limit). Where llama.cpp's router
starts one server process per model, every model here is an Engine in the one process.

```bash
./build/apps/ninfer-serve --models-dir models --models-max 1 --model-suspend \
  --max-context 65536 --sleep-idle-seconds 600
```

- `--models-dir DIR` serves every `.ninfer` directly in `DIR` under its file stem, and every
  subdirectory holding exactly one `.ninfer` under the subdirectory's name.
- `--models-preset FILE` is an INI file in llama.cpp's preset format. `[*]` holds options for every
  model; any other section is a model: `model = PATH` (or `artifact`), `alias = a, b` for further
  names, `load-on-startup = true`, and any serve option without its leading dashes, as in a
  [launch configuration file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files): `kv-capacity = 65536`, a switch
  `model-suspend = true` or `false`, and every other word (`device-profile = off`) the option's
  value. A section named after a model of `--models-dir` configures that model and needs no path.
  Comments start with `;` or `#`.
- Each model's options are layers, lowest first: `[*]`, the model's own section, the router's
  `--config` files, then the router's command line. A later layer overrides an earlier one by the
  rules of [launch configuration files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files). Each model is
  configured exactly as a single-model server started with those options would be, except that the
  host, port and API key are the router's.

A request names its model in the body's `model` field (POST) or in the `model` query parameter
(GET); a request that names none gets the most recently used loaded model. A model that is not
loaded is loaded first, or woken when it sleeps, unless `--no-models-autoload` is set (per request,
`?autoload=0|1` overrides it; `--models-autoload` names the default); the request then fails with
503 `model_not_loaded`. An unknown name
is a 404 `model_not_found`, and a failed load a 503 `model_load_failed`.

To make room, the least recently used model without requests in flight goes to sleep when it was
started with [`--model-suspend`](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#model-suspend), and is unloaded otherwise. A sleeping model keeps
its Engine, host caches and retained conversations and gives back its device memory; it wakes in
about two seconds where a cold load takes over ten (27B, RTX 3090: 1.8 s against 11.6 s), and its
retained conversations reuse their prefixes as before. A model with requests in flight is never put
to sleep or unloaded under them: the request that needs the room waits for them to finish (up to
ten minutes, then 503). When every loaded model has requests in flight and the request has waited
`--models-switch-seconds N` (default 30), the least recently used busy model that has been loaded
for `--models-hold-seconds N` (default 60) drains: it takes no new requests, which wait as for a
model that is not loaded, finishes the ones it runs, and then makes way, and the room it leaves goes
to the model the waiting request asked for before any other. A model under constant load so lets
the others in after the switch delay plus its longest running request, and the hold time keeps two
loaded models from changing places on every request. `--models-switch-seconds 0` never drains a
model. `--sleep-idle-seconds N` puts a model idle for N seconds to sleep (it needs
`--model-suspend`) and `--unload-idle-seconds N` unloads one; both apply to a single-model server
too. Only requests count as use: polling a model's state (`/props`, `/metrics`, `/slots`) does not
keep it awake. A model whose Engine fails Engine-wide is unloaded and loads again on its next request
(see [Stop the server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server)).

On an RTX 3090 with Ternary Bonsai 2 27B and Qwen3.8-27B in the catalog (`--models-max 1
--max-concurrency 8`), eight clients sent Bonsai 512-token requests one after another and a ninth
asked Qwen3.8-27B for 16 tokens 30 s in. Its answer came 54.8 s later: the 30 s switch delay,
Bonsai's running requests (7.8 s) and Qwen's load (10.9 s). Without draining it waited 224.3 s,
until the eight clients stopped. Bonsai's longest request took 29.5 s against 16.6 s: the requests
sent during the switch waited for Qwen's answer and Bonsai's load (8.8 s).

| Method and path | Behavior |
|---|---|
| `GET /models` | every catalog model: `status.value` (`unloaded`, `loading`, `loaded`, `sleeping`, `unloading`), `status.args` (its serve arguments), `status.draining` while a loaded model takes no new requests to make way for another, `status.failed` and `status.error` after a failed load, `aliases`, `path`; a loaded or sleeping model adds the fields of [`GET /v1/models`](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#models) |
| `POST /models/load` | `{"model": "<id>"}`: load the model, or wake it when it sleeps |
| `POST /models/unload` | `{"model": "<id>"}`: unload it once its requests have finished |
| `POST /models/sleep` | `{"model": "<id>"}`: NInfer's addition, put an idle model to sleep; `409 model_busy` while it has requests |
| `GET /models/sse` | one event per status change: `{"model": "<id>", "event": "model_status", "data": {"status": "<state>"}}`, with `failed` and `error` after a failed load |

Read-only endpoints (`/props`, `/slots`, `/v1/load`, `/metrics`, `/v1/models/{id}/residency`) report
a sleeping model as it is and neither load nor wake it. Neither do `/tokenize`, `/detokenize` and
`/apply-template`, which run on the host. The `/models` routes exist on a single-model server too,
whose catalog is its one model.

## Copies of one model

`--copies "0;1"` loads the artifact once per device list, separated by `;`, and serves the copies
under the model's one name at one address: every copy is an Engine in the one process, with its own
weights, caches and `--max-concurrency` requests. A list of several devices is one copy split over
them, as `--devices` splits it, so `--copies "0,1;2,3"` runs two copies of two GPUs each. Every
other option applies to each copy; one that needs several devices (`--tensor-parallel`,
`--stage-layers`) is dropped for a copy that has one.

```bash
./build/apps/ninfer-serve models/qwen4-35b-a3b.ninfer --copies "0;1" --max-concurrency 8
```

Each request goes to the copy that will answer it first by this rule: the bytes of the prompt that
the copy has not read yet, plus 32 KiB for every request it is running, plus 128 KiB for every
request that would wait there for a place. A conversation therefore returns to the copy that holds
its prefix, and new conversations spread over the copies. The server remembers what a copy read by
hashes of the conversation's text, at every message and every 4 KiB; a model's reasoning does not
count, because clients leave it out of the next turn.

- `/v1/models` lists the model once. A copy after the first one is `NAME@2`, `NAME@3`: a request that
  names such an id runs on that copy, and `/metrics`, `/slots`, `/props` and `/v1/load`, which report
  the first copy, report another with `?model=NAME@2`. The request counters of `/metrics` count all
  copies.
- `/health` stays `ok` while one copy serves. Requests go around a copy whose Engine failed.
- `--prefix-cache-file`, `--disk-kv-path` and `--expert-map` get the suffix `.copy2`, `.copy3` for the copies after
  the first, so each keeps its own file.
- Every copy holds its whole share in host memory too: an n-gram table with `--ngram-residency
  ram`, host experts and `--host-kv-mib` count once per copy.
- `--copies` serves one artifact: it excludes `--device`, `--devices` and the router's
  `--models-dir` and `--models-preset`.

Copies multiply the speed of many requests at once; one request runs at the speed of one copy. For
one fast request, or a model larger than one card, split the model instead
(`--devices`, `--tensor-parallel`). Qwen4-35B-A3B UD-IQ4_XS on two RTX 3090 (390 W and 350 W, PCIe
4.0 x8 each), 16,384-token contexts, `--kv-dtype int8`, no drafts, 16 places per copy, 512 tokens a
request, decode tok/s of all requests together:

| Requests at once | One GPU | `--copies "0;1"` | `--devices 0,1 --tensor-parallel` |
|---:|---:|---:|---:|
| 1 | 176.4 | 173.0 | 196.7 |
| 2 | 267.6 | 349.9 | 198.5 |
| 4 | 394.8 | 537.5 | 345.6 |
| 8 | 566.3 | 801.9 | 538.2 |
| 16 | 633.2 | 1,136.2 | 555.4 |

With 32 requests one GPU runs 16 and queues the rest: the batch, prompts included, gives 420 tok/s
there and 772 tok/s over two copies.
