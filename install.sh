#!/bin/bash
# install.sh — set up HaloVideoStudio (MiniMax-H3 video + audio on Apple MLX) on an Apple Silicon Mac.
#
#   ./install.sh              create mmh3turbo_env/.venv and install the pinned Python packages (about 1.5 GB)
#   ./install.sh --models     ... and download the MiniMax-H3 weights (~47 GB, resumable, one connection)
#   ./install.sh --models --yes   do not ask before the big download
#
# The H3 weights go to ~/.cache/huggingface/hub (where the mmh3turbo package looks) and ~/.cache/mmh3turbo.
# Nothing is downloaded without --models (or your "y" at the prompt).  READ THE LICENCE FIRST: see README.md / NOTICE.
# MiniMax-H3 may NOT be used (or its outputs displayed) in the EU, the UK, South Korea or the USA.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_MODELS=0; ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    --models) WITH_MODELS=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

echo "=== [1/4] checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only (MLX runs on Apple Silicon)."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
[ "$RAM_GB" -ge 32 ] || echo "[warn] MiniMax-H3 peaks at about 22-31 GiB while a job runs: 32 GB is the practical minimum, 48 GB is comfortable."
echo
echo "NOTICE: the MiniMax-H3 licence excludes the EU, the UK, South Korea and the USA (use AND display of the model or its outputs)."
echo "        By installing the weights you accept https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"

echo "=== [2/4] Python 3.11 environment ==="
ENV=mmh3turbo_env/.venv
if [ ! -x "$ENV/bin/python" ]; then
  mkdir -p mmh3turbo_env
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 "$ENV"
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv "$ENV"
  else
    echo "[error] need uv or Python 3.11.  Install one:  brew install uv   (or: brew install python@3.11)"; exit 1
  fi
fi
echo "=== [3/4] installing pinned packages (requirements-video.lock.txt) ==="
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$ENV/bin/python" -r requirements-video.lock.txt
else
  "$ENV/bin/python" -m pip install --upgrade pip >/dev/null
  "$ENV/bin/python" -m pip install -r requirements-video.lock.txt
fi
"$ENV/bin/python" -c "from importlib.metadata import version; print('mmh3turbo', version('mmh3turbo'), 'OK')"

echo "=== [4/4] model weights ==="
if [ "$WITH_MODELS" = "0" ] && [ -t 0 ] && [ ! -f watchdog/DONE_h3 ]; then
  read -r -p "Download the MiniMax-H3 weights now (~47 GB)? [y/N] " answer
  case "$answer" in y|Y|yes) WITH_MODELS=1; ASSUME_YES=1 ;; esac
fi
if [ "$WITH_MODELS" = "1" ] && [ "$ASSUME_YES" = "0" ]; then
  read -r -p "Download ~47 GB (resumable)? [y/N] " answer
  case "$answer" in y|Y|yes) ;; *) echo "skipped."; WITH_MODELS=0 ;; esac
fi
if [ "$WITH_MODELS" = "1" ]; then
  echo "downloading (safe to stop with Ctrl-C and run again: it resumes) ..."
  caffeinate -i bash watchdog/dl_watchdog_h3.sh
  [ -f watchdog/DONE_h3 ] && echo "weights complete." || { echo "[warn] the download stopped before it finished: run ./install.sh --models again."; exit 1; }
else
  echo "weights not installed. Later:  ./install.sh --models"
fi

echo
echo "Done. Start it with:  ./start.sh    (or double-click 'Start HaloVideoStudio.command')"
echo "Then open http://127.0.0.1:8096"
