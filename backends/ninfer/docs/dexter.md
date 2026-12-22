# Dexter-1

NInfer runs Steelman Labs' [Dexter-1 0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B)
(`DexterPolicy`), a vision-language-action model that moves the mouse. It reads a short task, the
screen, a magnified crop around the cursor and the cursor's last two seconds, and answers with the
next four rows of cursor positions and buttons. It writes no text: one step is one forward pass of
about 1,100 tokens, so the time of that pass is the time the user waits.

`ninfer-serve` takes a Dexter artifact like any other and then speaks the protocol of the release's
own `dexter-server`, so its [clients, MCP server and plugins](https://github.com/Steelman-Labs/dexter)
connect without a change. It is a family of its own: `src/models/dexter` (layout, kernels,
executor), `include/ninfer/action.h` (the Engine route for models that answer with actions) and
`src/serve/dexter_server`.

## Run

```bash
hf download WaveCut/Dexter-1-0.8B-NInfer-all Dexter-1-0.8B-INT8-ninfer-v3.ninfer --local-dir models
ninfer-serve --config configs/dexter-1.ini
```

The server listens on port 8765, the one the release's client looks for:
`DEXTER_SERVER_URL=ws://HOST:8765/ws`. `--api-key` sets the key the client gives as
`DEXTER_API_KEY`.

An action model takes `--host`, `--port`, `--api-key`, `--model-id`, `--device`,
`--max-concurrency` (the clients at once, one by default), `--log-level`, `--log-colours` and
`--gpu-clock-floor`; the server names any other option and stops. KV formats, drafting, text
endpoints, pipeline stages and tensor parallelism have no meaning for one forward pass of an 0.8B
model on one GPU.

## The two artifacts

| File | Matrices of the towers | Size | GPU memory while serving |
|---|---|---:|---:|
| `Dexter-1-0.8B-INT8` (recommended) | INT8 codes, an FP16 scale per 64 weights; the rows they multiply are rounded to INT8 as well | 1.08 GiB | 1.2 GiB |
| `Dexter-1-0.8B-BF16` | BF16, as the release runs them | 1.61 GiB | 1.7 GiB |

Norms, biases, the position table and the heads are FP32 in both; the patch embedding, the merger
and the token table BF16.

## Latency

Milliseconds from the last frame's departure to the whole answer, the client on the server's host:
the median of 130 steps back to back over the WebSocket and, in brackets, the 95th percentile. The
frames are 102 JPEG screenshots of 1280x800.

| | RTX 3090 | RTX 4090 | RTX 5090 |
|---|---:|---:|---:|
| **A new screen** | | | |
| INT8 | 29.6 (34.5) | 13.1 (13.9) | 11.1 (11.5) |
| BF16 | 44.1 (48.6) | 20.5 (21.1) | 16.2 (16.6) |
| The release's PyTorch server | | 90.6 (102.3) | |
| **The same screen, the cursor moved** | | | |
| INT8 | 17.2 (20.7) | 7.8 (8.1) | 6.6 (6.6) |
| BF16 | 27.4 (33.6) | 11.9 (12.1) | 11.4 (11.4) |
| The release's PyTorch server | | 87.0 (90.9) | |
| **The same screen, the cursor at rest** | | | |
| INT8 | 5.2 (5.3) | 2.8 (3.2) | 3.0 (3.3) |
| BF16 | 10.4 (11.0) | 4.4 (4.7) | 5.4 (5.5) |
| The release's PyTorch server | | 86.7 (92.6) | |

The cards at their default power limits (350, 450 and 575 W), each in another host, so the RTX 5090
and RTX 4090 columns also differ by their CPUs. At the pace of the release's client, a step every
133 ms, the GPU's clock falls between steps: INT8 takes 30.2, 17.8 and 5.9 ms on the RTX 3090, 14.3,
8.5 and 3.4 on the RTX 4090 and 11.2, 6.7 and 3.2 on the RTX 5090, the PyTorch server 91.4, 90.8 and
89.3 on the RTX 4090.

Below 67 ms the client's timing no longer depends on the server. The release's client captures 30
frames a second, asks at every fourth and plays a row per frame. In a simulation with its own
player, the PyTorch server's times on an RTX 4090 give 5.7 steps a second and 108 ms from a frame
to the first row that answers it; every time in the NInfer rows above gives the 7.5 steps a second
the model was trained at, and 33 ms.

### INT8 on the RTX 3060

The built-in RTX 3060 profile groups blocks that read the same weight tile. This lets several
token tiles reuse those weights in L2. The schedule applies to INT8 weight matrices larger than
2 MiB and passes of 320 to 3,712 rows after padding to a multiple of 64. Shorter passes keep the
usual block order, including the step with the cursor at rest below.

These times cover one executor step with decoded frames. They exclude JPEG decoding and transport.
Each cell gives the median and p95 in milliseconds for Dexter-1 0.8B INT8.

| Screen and cursor | Tokens computed | Usual block order | RTX 3060 profile with grouped blocks |
|---|---:|---:|---:|
| New screen | 1,098 | 70.132 (70.368) | 65.173 (65.503) |
| Same screen, cursor moved | 618 | 38.343 (38.501) | 35.723 (35.916) |
| Same screen, cursor at rest | 170 | 9.600 (9.646) | 9.617 (9.656) |

RTX 3060 12 GB at 170 W, Ubuntu 24.04, driver 580.178.04, CUDA 12.8, 1,280 × 800 frames.
Both runs used the same device profile apart from the block order. Each case had three rounds
of 12 warm-up and 48 timed steps, with the run order rotated each round. The median fell by
7.1% and 6.8% in the first two cases. At rest it rose by 0.17%.

## Endpoints

| Route | |
|---|---|
| `/ws` | the release's WebSocket protocol, version 106: msgpack messages, one session per connection |
| `POST /v1/step` | one step per request, for clients that keep no socket ([below](#one-step-per-request)) |
| `DELETE /v1/step/SESSION` | ends such a session |
| `GET /health`, `GET /v1/models` | as the other models' |

### One step per request

`POST /v1/step` takes what the client saw since its last call and returns the rows that follow. The
body is a msgpack map (`Content-Type: application/msgpack`) or JSON, where a frame is base64. The
answer comes in the same form.

```python
import msgpack, requests

session = requests.Session()
answer = msgpack.unpackb(session.post("http://127.0.0.1:8765/v1/step",
    headers={"Content-Type": "application/msgpack"},
    data=msgpack.packb({
        "session_id": "task-1",
        "instruction": "Click the Save button",
        "observations": [
            {"t": 12.000, "state": [0.41, 0.52, 0, 0, 0]},
            {"t": 12.033, "state": [0.42, 0.52, 0, 0, 0], "frame": jpeg},
        ],
    })).content)
```

- `session_id`: 1 to 64 letters, digits, `_` or `-`. The server keeps the session's cursor history,
  its last frames and the state computed for them between calls. It keeps as many sessions as
  `--max-concurrency` says; a new one takes the place of the one unused for the longest.
- `instruction`: needed in the first call. A different text later changes the task from that call
  on.
- `observations`: oldest first. `t` is in seconds and does not go back; `state` is x and y as
  fractions of the frame, the left and right button (0 or 1) and the scroll wheel. The model was
  trained on 30 observations a second. `frame` is a baseline JPEG. The last observation needs one,
  and a step also reads the one 200 ms earlier; the others may go without.
- The answer's `rows` are `state` rows 1/30 s apart, the first one for the time `first_t`.
  `step_status` is `none`, `complete` or `impossible`, `inference_ms` the server's own time.

A frame of a size the model was not trained on is refused with the largest crop it takes. Errors
are `{"error": {"message": …, "code": …}}` with status 400, 401 or 500.

A call costs what the WebSocket does. With INT8, calls back to back over one connection take 29.3 ms
on a new screen, 16.9 ms when the cursor moved and 5.0 ms on a still screen on an RTX 3090, 13.0, 7.7
and 2.8 on an RTX 4090 and 10.6, 6.4 and 2.7 on an RTX 5090. At the pace of the release's client a
call brings four captures with two frames, where the WebSocket has read the earlier ones already,
and takes up to 1.6 ms more.

## What runs

- **Frames.** The CPU reads a JPEG's Huffman codes only; the inverse DCT, the chroma upsampling, the
  colour conversion, the resize and the crop around the cursor run on the GPU and give the bytes of
  libjpeg-turbo and torchvision that the release feeds the model.
- **Prefix.** The task prompt, 476 screen tokens, 441 tokens of the crop, 60 cursor rows and 4 head
  tokens at 1280x800. A step computes what changed: a frame equal to the one before keeps its image
  embeddings, and the pass starts at the first token that differs, from the state of the recurrent
  layers the last pass left there and the keys and values before it. A step on a new screen computes
  the whole prefix, one with a moved cursor the crop and what follows it, one on a still screen the
  last 170 tokens. A step with reuse answers as one without, bit for bit.
- **Products.** Tensor-core kernels for the shapes of this model. One product writes the query,
  key, value and gates of a mixer; one writes both factors of a SwiGLU MLP and multiplies them; the
  two that end a block add to the residual and normalize for the next block in the same kernel.
- **INT8.** 64 weights share an FP16 scale and 64 activations an FP32 one. Before rounding, each
  column is divided by a factor that evens out its inputs and weights; norms and neighbouring
  matrices take the factors where they can. A row's codes are chosen together from the second
  moments of the matrix's inputs (GPTQ). The last 64 tokens, which the heads read, carry a second
  code with what the first left over.

## Checks

`ninfer_dexter_kernels_test` compares each kernel with FP64, `ninfer_dexter_host_test` the layout,
the cursor history and the JPEG reader with the release's values, `ninfer_dexter_protocol_test` the
messages. `ninfer_dexter_real_test` runs an artifact on recorded steps against the release's PyTorch
model in FP32, with the release's own BF16 run beside it ([variables](https://iamwavecut.github.io/ninfer-all/tests/)).

Distance from the release's model in FP32, beside the release's own BF16 run, the precision its
server uses. The 51 steps are the release's three parity fixtures and 48 steps on 16 drawn screens,
the cursor far from the target, on its way and near it; the 480 are those 48 with ten other tasks
each, so most ask for something the screen does not show. RTX 4090, means over the steps:

| | BF16 artifact | INT8 artifact | Release, BF16 |
|---|---:|---:|---:|
| Pointer, pixels, 51 steps: mean, median | 0.25, 0.10 | 0.42, 0.22 | 0.42, 0.29 |
| Pointer, pixels, 480 steps: mean, median | 1.12, 0.017 | 2.56, 0.036 | 1.69, 0.026 |
| Steps of the 480 with the pointer over 8 pixels away | 7 | 13 | 14 |
| Gesture logits, 51 and 480 steps | 0.023, 0.022 | 0.042, 0.038 | 0.056, 0.049 |
| Same gesture, 51 and 480 steps | 51, 480 | 51, 478 | 51, 480 |
| Status probabilities, 51 and 480 steps | 0.0010, 0.0009 | 0.0014, 0.0019 | 0.0014, 0.0015 |
| Same status, 51 and 480 steps | 51, 480 | 51, 478 | 51, 480 |

The BF16 artifact is closer to FP32 than the release's own server in every row. The INT8 artifact is
closer in the gesture logits and farther in the status on the 480 steps, and its mean pointer
distance there comes from a few steps where the model wavers between two places (385 pixels at
most; the release's BF16 run 185). Its codes were chosen on 24 of the 48 drawn steps, from eight of
the screens; on the 240 further steps over the other eight the pointer is 2.25 pixels away against
the release's 2.75 and the status 0.0014 against 0.0012. An RTX 3090 gives the RTX 4090's INT8
answers bit for bit; an RTX 5090 rounds a little differently (status 0.0016 on the 51 steps, 0.0021
on the 480, 479 gestures and 477 statuses of 480). Neither artifact was scored on HardBench, and the
BF16 artifact is the one to take where an answer like the release's matters more than the
milliseconds.

## Convert

```bash
hf download SteelmanLabs/Dexter-1-0.8B --local-dir dexter-1-0.8b

python -m tools.convert --model dexter-1-0.8b --recipe dexter_bf16 \
  --out models/Dexter-1-0.8B-BF16-ninfer-v3.ninfer

# The second moments of every matrix's inputs, in the environment of the release's server. The steps
# the published file was made with are in its repository.
hf download WaveCut/Dexter-1-0.8B-NInfer-all --include 'calibration/*' --local-dir dexter-calibration
(cd dexter/server && uv run python …/tests/models/dexter/reference.py \
  --model …/dexter-1-0.8b --out fires --moments moments.safetensors \
  …/dexter-calibration/calibration/*.npz)

python -m tools.convert --model dexter-1-0.8b --recipe dexter_int8 --source moments=moments.safetensors \
  --out models/Dexter-1-0.8B-INT8-ninfer-v3.ninfer
```
