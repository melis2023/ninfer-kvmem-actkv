#!/usr/bin/env bash
# Both commit-tagged CUDA images must exist before moving either floating tag.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image="ghcr.io/$(printf '%s' "$GITHUB_REPOSITORY" | tr '[:upper:]' '[:lower:]')"
for cuda in 12.9 13.4; do
  docker buildx imagetools inspect "$image:cuda$cuda-${SHA:0:12}" >/dev/null
done
for cuda in 12.9 13.4; do
  current="$(python3.11 "$script_dir/master_push.py" current "$SHA")"
  if [[ "$current" != true ]]; then
    echo 'Master has newer release inputs; keeping commit tags only.'
    exit 0
  fi
  docker buildx imagetools create --tag "$image:cuda$cuda" "$image:cuda$cuda-${SHA:0:12}"
done
