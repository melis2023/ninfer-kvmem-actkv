# Run with Docker

## Choose an image

Choose `cuda12.9` for Pascal and Volta, or `cuda13.4` for consumer Blackwell.
Both images cover Turing, Ampere and Ada. See the [GPU compatibility chart](https://iamwavecut.github.io/ninfer-all/docs/gpus.html).
A layer pipeline (`--devices`) can use any combination of GPUs in the same image.

The host needs a compatible NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## Download and start a model

This example runs Ternary Bonsai 2.5 PQ2_0 on a 24 GB card.
For Pascal or Volta, change the tag to `cuda12.9`.

```bash
image=ghcr.io/iamwavecut/ninfer-all:cuda13.4
docker run --rm -v "$PWD/models:/models" "$image" download bonsai2.5-27b-pq2_0
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache "$image" run bonsai2.5-27b-pq2_0
```

When the server is ready, send a chat request from a second terminal.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2.5-27b","messages":[{"role":"user","content":"Hello"}]}'
```

## Tags and storage

The [release pipeline](https://iamwavecut.github.io/ninfer-all/docs/maintainer/release-process.html) packages Debian 13 images from the
native Linux x64 archives. Windows and Linux packages cover the same GPU architectures.

| Image tag | Toolkit | Embedded GPU architectures |
|---|---|---|
| `ghcr.io/iamwavecut/ninfer-all:cuda12.9` | CUDA 12.9.2 | `sm_60`, `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89` |
| `ghcr.io/iamwavecut/ninfer-all:cuda13.4` | CUDA 13.4.3 | `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120a` |

- **Tags.** `cuda12.9` and `cuda13.4` update after both Linux CUDA builds and both Docker jobs succeed for the
  current `master`. Windows builds do not block them.
  Pin a build with `cuda12.9-<commit12>` or `cuda13.4-<commit12>`, where `commit12` is the first
  12 hexadecimal characters of its commit SHA. Both images must build before either floating tag
  moves. The pipeline no longer updates `latest` or `multi` tags.
- **Volumes.** `/models` holds artifacts, `/cache` the device profile measured on first start, and
  `/grafts/<model>/` optional [prompt grafts](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#prompt-grafts).
- **Verification.** The packaging jobs verify the native archives and build both images.
  They do not run inference on a GPU.

## Commands

| command | runs |
|---|---|
| `serve`, `ninfer`, `perplexity`, `calibrate`, `ngram-profile` `[args]` | that binary with any artifact and flags; `serve` listens on `0.0.0.0:8080` unless its flags or `--config` files give `host` or `port`. The image keeps the [configuration files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files) in `/opt/ninfer/configs`: `docker run -w / ... serve --config /opt/ninfer/configs/<file>.ini` |
| `run <model> [profile]` (the default: `run qwen38-27b`) | the [launcher profiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) of `scripts/run.sh` for the official `qwen38-27b` and `qwen36-35b-a3b`, with its `NINFER_*` overrides (`-e NINFER_SPEC=mtp`, `-e NINFER_CONTEXT=131072`, ...); any other model of `scripts/model-catalog.txt` with its launch configuration, options after `--` going to the server |
| `download <key>` | `scripts/download-model.sh` into `/models`: any key of `scripts/model-catalog.txt` (`download --list`) with what it needs |

Run the official Qwen3.8-27B with the measured `tuned` profile at `http://localhost:8080/v1`.

```bash
docker run --rm -v "$PWD/models:/models" ghcr.io/iamwavecut/ninfer-all:cuda13.4 download qwen38-27b
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache \
  ghcr.io/iamwavecut/ninfer-all:cuda13.4 run qwen38-27b
```

[Compose](../compose.yaml) configures the GPU, port and volumes. Download the model once and start the service.

```bash
docker compose run --rm ninfer download qwen38-27b
docker compose up -d --wait
```

Compose waits for `GET /health` to succeed after model warmup.
For Pascal and Volta, run `NINFER_CUDA_TAG=cuda12.9 docker compose up -d --wait`.
Compose defaults to `cuda13.4`. The published images select the multiarch binary automatically.
Both published images include the Ada FP8 kernels. Enable FP8 activations on Ada with `--ada-fp8`.
`docker build -t ninfer .` builds one executable for `75`, `80`, `86`, `89` and `120a` from source.
Use `--build-arg ARCHS=89` for Ada alone or `--build-arg 'ARCHS=86 89'` for separate Ampere and Ada executables.
