#!/usr/bin/env bash
# Container entrypoint. Prefer the GPU's own build, including sm89 for Ada FP8.
# A source image with only sm86 can still run on Ada with A16 activations.
#
#   run <model> [profile]     scripts/run.sh: the measured serving profiles (default: run qwen38-27b),
#                             or a key of model-catalog.txt with its launch configuration
#   download <key>|--list     scripts/download-model.sh into /models
#   ninfer | serve | perplexity | calibrate | ngram-profile [args]   the binary itself; serve
#                             listens on NINFER_HOST:NINFER_PORT unless the arguments or their
#                             --config files give host and port
#   anything else             executed as given
#
# GPUs that need different builds (a layer pipeline with --devices across, say, an RTX 2080 Ti and
# an RTX 3090) take `multi`, a build containing all selected architectures,
# where every card runs its own kernels. Without it they take the build of the oldest
# card, which the newer cards run from its PTX: slower there, and compiled at the first start.
# An image that carries only `multi` runs it on every GPU.
#
# NINFER_IMAGE_ARCH=sm60|sm61|sm70|sm75|sm80|sm86|sm89|sm120a|multi skips detection.
set -euo pipefail
home=/opt/ninfer
: "${NINFER_HOST:=0.0.0.0}" "${NINFER_PORT:=8080}"

# The build of one compute capability, or nothing for an unsupported one.
build_of() {
  case "${1// /}" in
    6.0) printf 'sm60' ;;
    6.1) printf 'sm61' ;;
    7.0) printf 'sm70' ;;
    7.5) printf 'sm75' ;;
    8.0) printf 'sm80' ;;
    8.6|8.7) printf 'sm86' ;;
    8.9)
      if [[ ! -x "$home/sm89/ninfer-serve" && ! -x "$home/multi/ninfer-serve" &&
            -x "$home/sm86/ninfer-serve" ]]; then
        printf 'sm86'
      else
        printf 'sm89'
      fi ;;
    12.0) printf 'sm120a' ;;
  esac
}

select_arch() {
  if [[ -n "${NINFER_IMAGE_ARCH:-}" ]]; then
    printf '%s' "$NINFER_IMAGE_ARCH"
    return
  fi
  local capabilities
  if ! capabilities="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" ||
     [[ -z "$capabilities" ]]; then
    printf 'No GPU visible in the container. Start it with --gpus all (docker run) or a GPU\n' >&2
    printf 'reservation (compose), with the NVIDIA Container Toolkit installed on the host.\n' >&2
    exit 1
  fi
  local builds=() capability build
  while read -r capability; do
    [[ -n "$capability" ]] || continue
    build="$(build_of "$capability")"
    if [[ -z "$build" ]]; then
      printf 'Compute capability %s is not supported: NInfer runs on 6.0/6.1 (Pascal), 7.0 (Volta),\n' "$capability" >&2
      printf '7.5 (Turing), 8.0/8.6 (Ampere), 8.9 (Ada) and 12.0 (Blackwell).\n' >&2
      printf 'NINFER_IMAGE_ARCH=sm60|sm61|sm70|sm75|sm80|sm86|sm89|sm120a|multi overrides the detection;\n' >&2
      printf 'CUDA_VISIBLE_DEVICES hides a GPU from the container.\n' >&2
      exit 1
    fi
    builds+=("$build")
  done <<<"$capabilities"
  local unique
  unique="$(printf '%s\n' "${builds[@]}" | sort -u)"
  if [[ -x "$home/multi/ninfer-serve" && ( "$(wc -l <<<"$unique")" -gt 1 || ! -d "$home/${builds[0]}" ) ]]; then
    printf 'multi'
  elif [[ "$(wc -l <<<"$unique")" -gt 1 ]]; then
    # The oldest card's build also runs on the newer ones.
    for build in sm60 sm61 sm70 sm75 sm80 sm86 sm89 sm120a; do
      grep -qxF "$build" <<<"$unique" && break
    done
    printf 'GPUs of several architectures (%s): running the %s build on all of them; a multiarch\n' \
      "$(tr '\n' ' ' <<<"$unique" | sed 's/ $//')" "$build" >&2
    printf 'image runs each card on its own code.\n' >&2
    printf '%s' "$build"
  else
    printf '%s' "${builds[0]}"
  fi
}

command="${1:-run}"
(( $# )) && shift
case "$command" in
  download)
    exec "$home/download-model.sh" "$@" ;;
esac

arch="$(select_arch)"
bin="$home/$arch"
[[ -x "$bin/ninfer-serve" ]] || { printf 'This image has no %s build.\n' "$arch" >&2; exit 1; }

case "$command" in
  run)
    model="${1:-qwen38-27b}"
    graft_dir="${NINFER_GRAFT_DIR:-/grafts/$model}"
    exec env NINFER_SERVER="$bin/ninfer-serve" NINFER_GRAFT_DIR="$graft_dir" \
      "$home/run.sh" "$model" "${@:2}" ;;
  ninfer) exec "$bin/ninfer" "$@" ;;
  serve)
    # ninfer-serve binds 127.0.0.1 by default, which nothing outside the container reaches. The
    # container's address is the first configuration layer: the caller's --config files and
    # options override it. The artifact, when given, stays the first argument.
    if [[ $# -gt 0 && "$1" != -* ]]; then
      exec "$bin/ninfer-serve" "$1" \
        --config <(printf 'host = %s\nport = %s\n' "$NINFER_HOST" "$NINFER_PORT") "${@:2}"
    fi
    exec "$bin/ninfer-serve" \
      --config <(printf 'host = %s\nport = %s\n' "$NINFER_HOST" "$NINFER_PORT") "$@" ;;
  perplexity) exec "$bin/ninfer-perplexity" "$@" ;;
  calibrate) exec "$bin/ninfer-calibrate" "$@" ;;
  ngram-profile) exec "$bin/ninfer-ngram-profile" "$@" ;;
  *) exec "$command" "$@" ;;
esac
