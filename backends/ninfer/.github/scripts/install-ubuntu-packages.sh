#!/usr/bin/env bash
# These packages all come from Ubuntu. A hosted runner also has unrelated vendor feeds.
set -euo pipefail
sources=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$sources" ]]; then
  sources=/etc/apt/sources.list
fi
apt=(sudo apt-get -o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=- -o Acquire::Retries=3)
"${apt[@]}" update -qq
"${apt[@]}" install -y "$@" > /dev/null
