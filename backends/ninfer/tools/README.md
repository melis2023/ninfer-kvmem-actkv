# NInfer tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](https://iamwavecut.github.io/ninfer-all/).
To build your own weights, use the [weight conversion guide](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The maintained environment uses Python 3.11.

Python tools are independent of CMake; there is no `NINFER_BUILD_TOOLS` option.

## Task index

| Task | Location |
|---|---|
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html) |
| Convert a Basalt Flash-Next pack and serving JSON | [`convert/basalt.py`](convert/basalt.py), [`convert/basalt_config.py`](convert/basalt_config.py); [guide](https://iamwavecut.github.io/ninfer-all/docs/basalt-conversion.html) |
| Repack or verify v3 and v4 artifacts | [Package tool](artifact/pack.py), [expert order](artifact/order.py) and [PLE import](artifact/import_table.py) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| Count the bytes one decoded token reads (roofline denominator) | [`decode_byte_accounting.py`](decode_byte_accounting.py) |
| Measure the card's sustained memory bandwidth | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu) |
| One-time upgrade of official v2 artifacts | [`upgrade_ninfer_v2_to_v3.py`](upgrade_ninfer_v2_to_v3.py), with positional `INPUT OUTPUT` paths |
| Run benchmark matrices | [`bench/`](https://iamwavecut.github.io/ninfer-all/tools/bench/) |
| Reference measurements against a running server (the suites behind the [reference tables](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html)) | [`bench/refbench.py`](https://iamwavecut.github.io/ninfer-all/tools/bench/#reference-measurements-refbenchpy) |
| FP64 reference forward of Qwen3.8-Flash-Next for golden tensors | [`reference/qwen4_exp.py`](reference/qwen4_exp.py) |
| FP64 reference forward of Gemma 4 26B-A4B over its GGUF: golden tensors, per-token NLL and the assistant's drafts | [`reference/gemma4.py`](reference/gemma4.py) |
| Measure external Serve TTFT | [`bench/ttft/`](https://iamwavecut.github.io/ninfer-all/tools/bench/ttft/) |
| Watch a resident server: dashboard, and restart on a wedge | [`monitor/`](https://iamwavecut.github.io/ninfer-all/tools/monitor/) |
| Check long-context recall, cold prefill against a cached prefix | [`longctx_recall_probe.py`](longctx_recall_probe.py) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Measure the physical HBM read/copy ceiling | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#standalone-hbm-probe) |

## Standalone HBM probe

This maintainer probe has an explicit standalone CUDA build, independent of the CMake benchmark
targets. Build it with the project's CUDA toolkit for the card's architecture (`sm_86` for the RTX
30 and 40 series, `sm_120a` for Blackwell) and run it from the repository root:

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_86 tools/hbm_bandwidth_probe.cu \
  -o build/hbm_bandwidth_probe
./build/hbm_bandwidth_probe
```

The other `*_probe.cu` files in this directory are one-off measurements built the same way; most
give their purpose and build command at the top of the file.

## Artifact workflow

The common converter reads selected local sources and writes a `.ninfer` artifact plus its
`.conversion.json` report. These examples include the optional weights used by the official
artifacts. The input paths are placeholders for local checkpoint checkouts:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-27b \
  --out out/qwen3_6_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b --components text,vision,mtp,dflash2 --proposal \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen3.8-27b \
  --out out/qwen3_8_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.6-35B-A3B-base \
  --recipe qwen3_6_35b_a3b --components text,vision,mtp,dflash --proposal \
  --source dflash=/path/to/Qwen3.6-35B-A3B-DFlash \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-35b-a3b \
  --out out/qwen3_6_35b_a3b.ninfer
```

Inspect a result:

```bash
python3 -m tools.artifact.inspect out/qwen3_6_27b.ninfer --objects
```

Recipes, mixed sources, custom methods, resources and sharding are described in the
[conversion guide](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html). Numeric formats, layouts and framing are defined
by the references linked from the [documentation map](https://iamwavecut.github.io/ninfer-all/docs/).

## Benchmark orchestration

`tools/bench/run_ninfer_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_ninfer_bench_matrix.py --preset core --dry-run
python3 tools/bench/run_ninfer_bench_matrix.py --preset core
```

See [`tools/bench/README.md`](https://iamwavecut.github.io/ninfer-all/tools/bench/) and [`bench/README.md`](https://iamwavecut.github.io/ninfer-all/bench/) for the
orchestrator and executable contracts.

For request-arrival latency, use the managed Qwen3.8-27B NVFP4/FP8 TTFT campaign. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](https://iamwavecut.github.io/ninfer-all/tools/bench/ttft/).

## Serving smoke

After starting `ninfer-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.6-27b
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_27b.ninfer --backend mtp
```
