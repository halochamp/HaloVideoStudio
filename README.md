# HaloVideoStudio

A local **video studio** for Apple Silicon: **text- or image-to-video with stereo audio** using [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) through the `mmh3turbo` MLX port.
A web page at `http://127.0.0.1:8096` and a command-line channel (`videostudio.py`) that an AI agent can use. Everything runs on your Mac.

![HaloVideoStudio](docs/images/studio.png)

> **Licence warning.** MiniMax-H3 is licensed for use **worldwide except the European Union, the United Kingdom, South Korea and the United States**.
> Use or *display* of the model or its outputs outside that territory is not authorized. This project contains no H3 weights and shows no H3 output. Read [`NOTICE`](NOTICE) and the
> [model licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before you install the weights.

## Features

- 1-15 s clips with 32 kHz stereo audio, from a prompt (`gen`) or from a first and optional last frame (`i2v`).
- Sizes `256p 352p 480p 576p 704p 720p 768p 1080p square portrait vertical` (or any width/height that is a multiple of 32).
- Low-RAM mode on by default (the MLX buffer cache is capped: -3.6 GiB, identical output). One job at a time, every job is its own process, memory is returned when it exits.
- **Models window**: download, pause and delete the model (to the Trash) with buttons on the page; the download (about 51 GB) goes on where it stopped, every big file is checked, and the server reports "ready" only when every file is in place.
- The CLI prints one JSON object per command; on success you get the `.mp4`, the audio, a contact sheet and the measured peak memory.
- **Prompts must be English**: Thai prompts are ignored by the model (the server refuses mostly-Thai ones).

## Requirements

- Apple Silicon Mac with **32 GB RAM or more** (H3 peaks at about 22 GiB at 352p and 31 GiB at 768p; 48 GB is comfortable), about 55 GB of free disk, `brew install uv ffmpeg`.
- Close other big local models first: H3 needs the memory (optional guard: `VIDEOSTUDIO_BIG_PORTS=8085,8080`).

## Install

```bash
git clone https://github.com/halochamp/HaloVideoStudio.git
cd HaloVideoStudio
./install.sh              # checks this Mac and shows the model
./start.sh                # opens the page: press "โมเดล" (Models), then "ดาวน์โหลด" (Download)
```

Or double-click `Setup HaloVideoStudio.command`, which does both. From the command line: `python3 videostudio.py models`, then `models download|cancel|delete minimax-h3`.
The first download also makes a pinned Python 3.11 environment in `mmh3turbo_env/`. The weights go to `~/.cache/huggingface` and `~/.cache/mmh3turbo`, where the package looks for them.

## Use it

```bash
./start.sh                      # or "Start HaloVideoStudio.command"; opens http://127.0.0.1:8096
python3 videostudio.py gen "a red fox runs through snow, handheld camera" --res 352p --seconds 2 --no-wait
python3 videostudio.py i2v "she turns and smiles" --first-frame photo.png
python3 videostudio.py wait <id>     # <= 100 s per call; also: job, jobs, gallery, cancel, presets, status, stop
```

Measured on an M5 / 48 GB: 352p 2 s = 1.4 min, 352p 5 s = 3.2 min (23.2 GiB), 352p 15 s = 13.4 min (28 GiB). Thai guide: [`GUIDE_TH.md`](GUIDE_TH.md). Notes: [`docs/NOTES.md`](docs/NOTES.md).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VIDEOSTUDIO_PORT` | `8096` | web page and API port |
| `VIDEOSTUDIO_PYTHON` | `mmh3turbo_env/.venv/bin/python` | interpreter that runs `vs_runner.py` |
| `VIDEOSTUDIO_OUT`, `VIDEOSTUDIO_UPLOADS` | `outputs/`, `uploads/` | where clips and uploaded frames go |
| `VIDEOSTUDIO_BIG_PORTS` | empty | ports of other large local model servers; jobs are refused while one is open |

## Tests

`python3 -m unittest discover -s tests` (a fake runner: no weights, no GPU).

## Licence

The code is MIT. MiniMax-H3 and `mmh3turbo` have their own licences: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and [`NOTICE`](NOTICE).
Do not use this software to create deceptive, sexual or non-consensual imagery of real people; label AI-generated clips as such.
