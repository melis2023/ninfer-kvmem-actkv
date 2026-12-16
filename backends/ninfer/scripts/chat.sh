#!/usr/bin/env bash
set -euo pipefail

# Serve a model and open its chat in the browser once the server answers.
#
#   chat.sh <model> [profile] [-- server options]      the arguments of run.sh
#
# The page is the WebUI built into ninfer-serve (https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui, WebUI). NINFER_HOST and NINFER_PORT
# move the server as they do for run.sh; a --host or --port among the server options moves it too,
# but this script does not read them and would open the page at the old address. NINFER_BROWSER names
# a program to open the page with instead of xdg-open; without either the address is printed.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
host="${NINFER_HOST:-127.0.0.1}"
[[ "$host" != '0.0.0.0' ]] || host='127.0.0.1'
url="http://$host:${NINFER_PORT:-8080}"

# /health answers 200 once the model is loaded; the first start on a card without a built-in profile
# calibrates it first, hence the half hour. The waiter ends with this process, which becomes run.sh.
server=$$
(
  for ((i = 0; i < 1800; i++)); do
    kill -0 "$server" 2>/dev/null || exit 0
    if curl -fs -m 5 -o /dev/null "$url/health" 2>/dev/null; then
      printf 'Chat: %s/\n' "$url"
      opener="${NINFER_BROWSER:-$(command -v xdg-open || true)}"
      [[ -z "$opener" ]] || "$opener" "$url/" >/dev/null 2>&1 || true
      exit 0
    fi
    sleep 1
  done
) &
exec "$root/run.sh" "$@"
