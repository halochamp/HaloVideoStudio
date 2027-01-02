# HaloVideoStudio — notes for coding agents

A local video studio: **MiniMax-H3** (text/image to video **with stereo audio**) through the `mmh3turbo` MLX port. Web UI at
<http://127.0.0.1:8096> and a command-line channel (`videostudio.py`) for ordering clips by query. Install: `./install.sh`; the model (43 GB to download, 44 GB on the disk) comes and goes with the page's Models window or `videostudio.py models [list|download|cancel|delete] minimax-h3` (ask the user first: size and licence).
Measurements and gotchas: [`docs/NOTES.md`](docs/NOTES.md). **Licence warning:** MiniMax-H3 excludes the EU, the UK, South Korea and the USA (`NOTICE`).

## Order videos

```bash
python3 videostudio.py gen  "a red fox runs through snow, handheld camera" --res 352p --seconds 2 --no-wait
python3 videostudio.py i2v  "she turns and smiles" --first-frame photo.png [--last-frame end.png]
python3 videostudio.py wait <id>           # blocks <= 100 s per call; repeat until done / error / cancelled
python3 videostudio.py job <id> | jobs | gallery [--limit N] | cancel <id> | presets | status | stop
```

- One JSON object per command; errors carry a `hint`. On `done`: `video` (mp4 path), `audio`, `strip` (contact sheet), `footprint_peak_gib`, `denoise_minutes`. `--out FILE.mp4` copies the clip.
- Even 352p takes minutes: use `--no-wait` then `wait <id>`. The CLI starts the server by itself (`start.sh --no-browser`); `stop` closes it.
- Sizes: `256p 352p 480p 576p 704p 720p 768p 1080p square portrait vertical` or `--width/--height` (multiples of 32). The scene must be **English** (a scene in Thai is refused); spoken words may be Thai: `The man (S1) says: <d>[Thai] สวัสดีครับ</d>`.
- The server holds no model memory: every job is its own process (`vs_runner.py` in `mmh3turbo_env/.venv`) and returns its memory (peak 6.5-14.5 GiB) when it exits. One heavy GPU job at a time.
- Low-RAM mode is on by default (`h3_stream.py` reads the weights from the SSD piece by piece, 23.1 -> 6.5 GiB at 352p 5 s, identical output); `defaults.json` `{"low_ram": false}` turns it off (22-31 GiB).
- Optional memory guard: `VIDEOSTUDIO_BIG_PORTS=8085,8080` makes the server refuse jobs while a large local model server listens on those ports (off by default).

## Layout

- `server.py` HTTP API + job queue (standard library only, imports no MLX) · `videostudio.py` CLI · `index.html` page · `start.sh` launcher
- `vs_runner.py` runs mmh3turbo with per-step progress and a real memory reading (refuses any version other than the audited 0.1.0)
- `h3_stream.py` low-RAM reading of the weights · `text_reader.py` makes the prompt reader from the GGUF of `weights/source_h3.txt` (run by the Models window; needs the environment's python)
- `static/` the look: `studio.css` (colours, cards, buttons) and `haloendeavor-logo.svg` are the same in the three Halo*Studio projects: change them together; `en_*.webp` is the mascot (empty page, working page). `server.py` serves only plain file names from it. Tell what the page says in Thai in `models.js` too: `THAI` translates the messages of `model_manager.py`
- `model_manager.py` downloads and deletes the model (page, CLI and install.sh all use it; the same file, `models.js`, `idle_exit.py` and `tests/test_model_manager.py` are in the three Halo*Studio projects: change them together) ·
  `model_list.py` what this studio offers · `weights/manifest_h3.txt` `repo@revision|path|size|sha256|place` · readiness = every file with its exact size, and the prompt reader made · state and logs in `model_state/` (git-ignored)
- `requirements-video.lock.txt` the pinned environment (Python 3.11). Overrides: `VIDEOSTUDIO_PYTHON`, `VIDEOSTUDIO_PORT`, `VIDEOSTUDIO_OUT`, `VIDEOSTUDIO_UPLOADS`

## Tests

`python3 -m unittest discover -s tests` (fake runner, no GPU, no weights). The real model is only exercised by an actual clip.
Edits to `server.py` / `index.html` need a server restart (`videostudio.py stop`); `vs_runner.py` changes apply to the next job.
Never print or copy a Hugging Face token. Do not modify files in the weights folders.
