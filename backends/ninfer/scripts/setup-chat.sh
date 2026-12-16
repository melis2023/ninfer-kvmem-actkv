#!/usr/bin/env bash
set -euo pipefail

# Picks a model for this machine's NVIDIA GPU, downloads it and opens its chat.
#
#   setup-chat.sh [model] [--gpu-memory-gib N] [--yes] [--no-start]
#
#   model              a key of model-catalog.txt instead of the question
#   --gpu-memory-gib   pick for a card of this size instead of the largest one nvidia-smi reports
#   --yes              do not ask; without a model, take the first one offered
#   --no-start         do not start the chat
#
# chat-models.txt lists, by GPU memory, the models whose launch configuration was measured on a card
# of that size or smaller. download-model.sh fetches the chosen one and what it needs; run this again
# to change the model, files already downloaded stay.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
catalog="$root/model-catalog.txt"
model=''; memory=''; ask=1; start=1
while (( $# )); do
  case "$1" in
    -h|--help) sed -n '4,16s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
    --gpu-memory-gib) memory="${2:?--gpu-memory-gib needs a number}"; shift ;;
    --yes) ask=0 ;;
    --no-start) start=0 ;;
    -*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    *) model="$1" ;;
  esac
  shift
done

field() { grep -v '^#' -- "$catalog" | awk -F'|' -v k="$1" -v n="$2" '$1 == k { print $n }'; }
download_bytes() { # the bytes of a key's own file and of those it needs
  local total needs need
  total="$(field "$1" 6)"; needs="$(field "$1" 8)"
  [[ "$needs" == '-' ]] || for need in ${needs//,/ }; do total=$((total + $(download_bytes "$need"))); done
  printf '%s' "$total"
}

if [[ -z "$memory" ]]; then
  gpu="$(nvidia-smi --query-gpu=memory.total,name --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -n 1 || true)"
  if [[ -n "$gpu" ]]; then
    memory="$(awk -F', ' '{ printf "%.2f", $1 / 1024 }' <<< "$gpu")"
    printf 'GPU: %s, %.0f GiB\n' "${gpu#*, }" "$memory"
  elif [[ -z "$model" ]]; then
    printf 'nvidia-smi reports no NVIDIA GPU. Give its memory (--gpu-memory-gib 12) or a model key.\n' >&2
    exit 1
  fi
fi
# A "24 GB" card reports a few MiB less than 24 GiB. The largest configuration of a model wins.
fits=()
while IFS= read -r line; do fits+=("$line"); done < <(
  awk -F'|' -v gib="${memory:-0}" '!/^#/ && $1 <= int(gib + 0.5) && !seen[$2]++' "$root/chat-models.txt")

if [[ -z "$model" ]]; then
  if (( ${#fits[@]} == 0 )); then
    printf 'No model here was measured on a card this small. Any key of model-catalog.txt can be given as the argument.\n' >&2
    exit 1
  fi
  printf '\nModels measured on a card of this size or smaller:\n'
  for i in "${!fits[@]}"; do
    IFS='|' read -r _ key _ ram <<< "${fits[$i]}"
    note=''
    (( ram == 0 )) || note=", needs $ram GiB of free RAM"
    printf '  %d) %s (%s GB to download%s)\n' "$((i + 1))" "$(field "$key" 10)" \
      "$(awk -v b="$(download_bytes "$key")" 'BEGIN { printf "%.1f", b / 1e9 }')" "$note"
  done
  printf '  or type any model key of model-catalog.txt\n'
  answer=''
  (( ! ask )) || read -r -p 'Choice [1]: ' answer
  if [[ -z "$answer" ]]; then
    answer=1
  fi
  if [[ "$answer" =~ ^[0-9]+$ ]]; then
    if (( answer < 1 || answer > ${#fits[@]} )); then
      printf 'There is no choice %s.\n' "$answer" >&2; exit 2
    fi
    IFS='|' read -r _ model _ _ <<< "${fits[$((answer - 1))]}"
  else
    model="$answer"
  fi
fi
case "$(field "$model" 2)" in
  model|adapter) ;;
  *) printf '%s is not a model key of model-catalog.txt (download-model.sh --list).\n' "$model" >&2; exit 2 ;;
esac
profile=''
for line in ${fits[@]+"${fits[@]}"}; do
  IFS='|' read -r _ key config _ <<< "$line"
  [[ "$key" == "$model" && "$config" != '-' ]] && profile="$config"
done

"$root/download-model.sh" "$model"
if (( start )); then
  exec "$root/chat.sh" "$model" ${profile:+"$profile"}
fi
printf 'Start it with: ./chat.sh %s\n' "$model${profile:+ $profile}"
