#!/usr/bin/env bash
set -euo pipefail

# Downloads one pinned artifact and the artifacts it needs, verifies each, and only then promotes
# it to its final name.
#
#   download-model.sh <key>     the artifact and what it needs (a model's n-gram table, an
#                               adapter's base model)
#   download-model.sh --list    every key with its size
#
# The file model-catalog.txt lists the repositories, revisions, sizes, digests and dependencies.
# See https://iamwavecut.github.io/ninfer-all/docs/models.html
# The qwen38-27b file includes MTP and DFlash2. It also supplies the reference 27B weights
# for the calculator at https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html
# Tests that require qwen36-27b need that exact artifact.
#
# Environment: NINFER_MODEL_DIR (default: models/ beside this script), NINFER_SKIP_SHA256=1 to accept
# a file on size alone.
#
# Uses aria2c (16 parallel ranges) when it is on PATH, since single-stream curl against these
# artifacts has been observed to throttle to ~1 MB/s or stall outright; falls back to curl
# otherwise. `apt-get install aria2` / `brew install aria2` to opt in.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
catalog="$root/model-catalog.txt"

entries() { grep -v -e '^#' -e '^[[:space:]]*$' -- "$catalog"; }
gib() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1073741824 }'; }

list() {
  local key kind repository revision file bytes sha256 needs config title
  while IFS='|' read -r key kind repository revision file bytes sha256 needs config title; do
    printf '  %-36s %-7s %6s GiB  %s\n' "$key" "$kind" "$(gib "$bytes")" "$title"
  done < <(entries)
}

usage() {
  printf 'usage: %s <key> | --list\n\n' "${0##*/}"
  list
}

if [[ ! -f "$catalog" ]]; then
  printf 'Missing %s\n' "$catalog" >&2
  exit 1
fi
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --list) list; exit 0 ;;
  '') usage >&2; exit 2 ;;
esac
if ! entries | cut -d'|' -f1 | grep -Fxq -- "$1"; then
  printf 'Unknown key: %s\n\n' "$1" >&2
  usage >&2
  exit 2
fi

model_dir="${NINFER_MODEL_DIR:-$root/models}"
file_size() { wc -c < "$1" | tr -d '[:space:]'; }

# Verifies a file against expected_size and, unless NINFER_SKIP_SHA256=1, expected_sha256.
# Used both for an existing artifact (so a same-sized-but-corrupt file is not accepted forever
# just because it happened to pass once, or was replaced out from under this script) and for a
# freshly downloaded part -- one check that cannot drift out of sync with itself. A missing
# sha256sum/shasum fails closed rather than silently promoting an unverified file: the whole
# reason these artifacts are checksummed is to catch a same-sized-but-corrupt file, and silently
# skipping that would defeat it, not just once, but for every future run on that host.
verify() {
  [ "$(file_size "$1")" = "$expected_size" ] || return 1
  [ "${NINFER_SKIP_SHA256:-0}" = '1' ] && return 0
  local actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum -- "$1" | cut -d' ' -f1)"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 -- "$1" | cut -d' ' -f1)"
  else
    printf 'No sha256sum or shasum found; cannot verify %s. Set NINFER_SKIP_SHA256=1 to accept it unverified.\n' "$1" >&2
    return 1
  fi
  [ "$actual" = "$expected_sha256" ]
}

# The key first, then what it needs, each once: an adapter needs its base model, which needs its
# table.
order=()
add() {
  local key="$1" line needs need
  [[ " ${order[*]-} " == *" $key "* ]] && return 0
  line="$(entries | awk -F'|' -v k="$key" '$1 == k')"
  if [[ -z "$line" ]]; then
    printf 'model-catalog.txt: %s needs %s, which it does not list\n' "${2:-a key}" "$key" >&2
    exit 1
  fi
  order+=("$key")
  needs="$(cut -d'|' -f8 <<< "$line")"
  [[ "$needs" == '-' ]] && return 0
  for need in ${needs//,/ }; do add "$need" "$key"; done
}
add "$1"

fetch() {
  local key="$1" kind repository revision file bytes sha256 needs config title
  IFS='|' read -r key kind repository revision file bytes sha256 needs config title \
    < <(entries | awk -F'|' -v k="$key" '$1 == k')
  expected_size="$bytes"
  expected_sha256="$sha256"
  local model="$model_dir/$file"
  # Staged under a digest-scoped name so that curl -C - can only ever resume the same artifact.
  # curl -C - resumes by appending at the current file length, without checking what wrote those
  # bytes, so a leftover partial of another file under the same name -- for instance the one an
  # older catalog listed, on any machine that ran an older script -- would be spliced onto the head
  # of this one: a file of entirely plausible size that is corrupt throughout. A name that carries
  # the catalog's sha256 means a resume can only ever continue the same artifact, and the checks
  # below are what promote it to the final name.
  local part="$model.${sha256:0:16}.part"

  if [ -f "$model" ]; then
    if verify "$model"; then
      printf 'Model already present: %s\n' "$model"
      return 0
    fi
    printf '%s\n' "Existing $model does not match the catalog's size and sha256; fetching the listed file." >&2
    # A v2 file from an earlier release does not load any more, but it does not need to be fetched
    # again either: tools/upgrade_ninfer_v2_to_v3.py rewrites it locally in a couple of minutes.
    printf '%s\n' "If it is the v2 file from an earlier release, you can upgrade it instead of downloading:" \
      "  python tools/upgrade_ninfer_v2_to_v3.py $model $model.v3 && mv $model.v3 $model" >&2
  fi

  printf 'Downloading %s (%s GiB)...\n' "$title" "$(gib "$bytes")"
  local url="https://huggingface.co/$repository/resolve/$revision/$file" status=0
  if command -v aria2c >/dev/null 2>&1; then
    # 16 parallel ranges over one file, not single-stream curl. On the Vast rental boxes this repo
    # downloads at ~98 MB/s over aria2c against the same throttled-to-~1MB/s (and once outright
    # stalled at 11 of 21 GiB) single-stream curl -- see https://iamwavecut.github.io/ninfer-all/scripts/multi-gpu-testing/. -c
    # resumes into the same .part name curl would use, and HuggingFace serves ranges fine.
    aria2c -x16 -s16 -c --file-allocation=none -d "$model_dir" -o "$(basename -- "$part")" "$url" || status=$?
  else
    curl -L -C - --fail --output "$part" "$url" || status=$?
  fi
  if [ "$status" -ne 0 ]; then
    printf '%s\n' 'Download failed. Run this script again to resume.' >&2
    exit 1
  fi

  if ! verify "$part"; then
    printf 'Downloaded file at %s does not match the catalog (%s bytes, sha256 %s).\n' \
      "$part" "$bytes" "$sha256" >&2
    printf '%s\n' "Delete it and run this script again. If it fails again, $repository has published" \
      'a newer file: download the latest NInfer-all release, whose catalog lists it.' >&2
    exit 1
  fi
  mv -f -- "$part" "$model"
  printf 'Model ready: %s\n' "$model"
  case "$key" in
    qwen38-27b) tests_variable='NINFER_QWEN3_8_27B_WEIGHTS' ;;
    qwen36-27b) tests_variable='NINFER_QWEN3_6_27B_WEIGHTS' ;;
    qwen36-35b-a3b) tests_variable='NINFER_QWEN3_6_35B_A3B_WEIGHTS' ;;
    *) tests_variable='' ;;
  esac
  [[ -z "$tests_variable" ]] || printf 'Point the tests at it with:  export %s=%s\n' "$tests_variable" "$model"
}

mkdir -p -- "$model_dir"
for key in "${order[@]}"; do fetch "$key"; done
