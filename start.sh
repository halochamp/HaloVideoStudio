#!/bin/bash
# Start the HaloVideoStudio server (http://127.0.0.1:8096). Safe to run twice: if it is already up, it only opens the page.
#   ./start.sh               start (or reuse) the server and open the browser
#   ./start.sh --no-browser  headless, used by videostudio.py
# The server is standard-library only, so any python3 works; the video model runs in mmh3turbo_env (one process per job).
cd "$(dirname "$0")" || exit 1
PORT="${VIDEOSTUDIO_PORT:-8096}"
URL="http://127.0.0.1:$PORT"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "VideoStudio is already running at $URL"
  [ "$1" != "--no-browser" ] && open "$URL"
  exit 0
fi

[ "$1" != "--no-browser" ] && (sleep 2; open "$URL") &
exec python3 server.py
