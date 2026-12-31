#!/bin/bash
# install.sh — get HaloVideoStudio ready on an Apple Silicon Mac.
#
#   ./install.sh                  check the system and list the model
#   ./install.sh ID [ID ...]      ... and download models here in the Terminal: minimax-h3 (43 GB)
#
# The easy way to get models is the "โมเดล" button of the page: download, stop, delete. The same from the command line:
#   python3 videostudio.py models          (then: models download|cancel|delete ID)
# Models go to ~/.cache/huggingface/hub and ~/.cache/mmh3turbo (where the mmh3turbo package looks); a download goes on where it stopped, and every big file is checked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in -h|--help) sed -n '2,9p' install.sh; exit 0 ;; -*) echo "unknown option: $1  (try --help)"; exit 2 ;; esac

echo "=== checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon (M1 or newer) is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" command -v ffmpeg >/dev/null 2>&1 || echo "[warn] ffmpeg is not installed (it makes the video files):  brew install ffmpeg"
[ "$RAM_GB" -ge 24 ] || echo "[warn] MiniMax-H3 takes 6.5 GiB (352p, 5 s) to 14.5 GiB (768p, 5 s) while a job runs; it has not been measured on a Mac with less than 24 GB."
echo
echo "NOTICE: the MiniMax-H3 licence excludes the EU, the UK, South Korea and the USA (use AND display of the model or its outputs)."
echo "        By downloading the model you accept https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"

if [ "$#" -gt 0 ]; then
  echo "=== downloading: $* ==="
  caffeinate -i python3 model_manager.py install "$@"
fi
echo
python3 model_manager.py list
echo
echo "Start it with:  ./start.sh    (or double-click 'Start HaloVideoStudio.command'). Get models with the button at the top right of the page."
