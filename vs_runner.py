#!/usr/bin/env python3
"""Runner shim: mmh3turbo's own CLI with per-step progress and a real memory reading.

Run ONLY with the interpreter of ``mmh3turbo_env/.venv`` (the server starts it as a subprocess, one per job, so every
GiB the DiT and the VAE decoder took goes back to the Mac when the job's process exits).

    mmh3turbo_env/.venv/bin/python vs_runner.py "prompt" -o outdir -r 352p --seconds 2 --steps 12 --seed 1 \
        [--first-frame a.png] [--last-frame b.png] [--width W --height H]

The arguments are mmh3turbo's own.  The shim only (1) forbids the network (the weights are placed by
model_manager.py; stock code would try to download a GGUF under a name that no longer exists upstream),
(2) makes ``Denoiser.run`` print ``step i/N`` (stock ``generate`` passes progress=False), and (3) prints a
``[videostudio] footprint_peak_gib=`` line when it exits (phys_footprint, what Activity Monitor calls memory;
ru_maxrss misses an MLX job's GPU buffers).  Everything else mmh3turbo prints is parsed by server.py.
"""
from __future__ import annotations

import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"       # before any import that could reach for the network
os.environ.setdefault("PYTHONUNBUFFERED", "1")

EXPECTED_VERSION = "0.1.0"               # the print format below is what server.py parses; a new release must be re-read first


def _check_version() -> None:
    from importlib.metadata import PackageNotFoundError, version
    try:
        found = version("mmh3turbo")
    except PackageNotFoundError:
        print("[videostudio] ERROR mmh3turbo is not installed in this environment", flush=True)
        raise SystemExit(3)
    if found != EXPECTED_VERSION:
        print(f"[videostudio] ERROR mmh3turbo {found} installed, {EXPECTED_VERSION} was audited and parsed "
              "(read the new source before using it)", flush=True)
        raise SystemExit(3)


def _apply_low_ram(mx) -> None:
    """Low-RAM mode (env VIDEOSTUDIO_LOW_RAM_CACHE_MIB > 0): the weights are read from the SSD piece by piece
    (h3_stream.py: 23 -> 6.5 GiB at 352p, same clip byte for byte), and MLX's buffer cache is capped so that freed GPU
    buffers go back to the Mac at once."""
    try:
        mib = int(os.environ.get("VIDEOSTUDIO_LOW_RAM_CACHE_MIB", "0") or 0)
    except ValueError:
        mib = 0
    if mib > 0:
        mx.set_cache_limit(mib * 2 ** 20)
        import h3_stream
        h3_stream.install()
        print(f"[videostudio] low_ram cache_limit_mib={mib} streamed=1", flush=True)


# H3's own tokens that stand only in its tokenizer_config.json (additional_special_tokens, ids from 151669 in this order).
# mmh3turbo reads tokenizer.json alone, so <d>, the mark of spoken words, fell to pieces.
H3_TOKENS = ("<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>")


def add_h3_tokens(tokenizer):
    from tokenizers import AddedToken
    if tokenizer.token_to_id("<d>") is None:
        tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in H3_TOKENS])
    if tokenizer.token_to_id("<d>") != 151669 or tokenizer.token_to_id("</d>") != 151670:
        raise SystemExit("H3 tokenizer: <d> has another id than in MiniMax-H3's tokenizer_config.json")
    return tokenizer


def _start_footprint_monitor() -> list[float]:
    import ctypes
    import threading
    import time

    gib = 2 ** 30
    peak = [0.0, 0.0]                    # of the whole job, of this stage
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_uint64 * 20)()

    def sample() -> None:
        while True:
            if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buffer)) == 0:
                now = buffer[9] / gib
                peak[0], peak[1] = max(peak[0], now), max(peak[1], now)
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    return peak


def main() -> int:
    _check_version()
    peak = _start_footprint_monitor()
    import atexit
    atexit.register(lambda: print(f"[videostudio] footprint_peak_gib={peak[0]:.2f}", flush=True))

    import mlx.core as mx
    _apply_low_ram(mx)
    import mmh3turbo.denoise as denoise
    original = denoise.Denoiser.run

    def run(self, text_emb, steps=20, seed=0, progress=True):  # noqa: ARG001 - generate() passes progress=False
        return original(self, text_emb, steps, seed, True)

    denoise.Denoiser.run = run
    import text_reader
    text_reader.install()
    import mmh3turbo.text_encoder as text_encoder
    load_tokenizer = text_encoder.load_tokenizer
    text_encoder.load_tokenizer = lambda path=None: add_h3_tokens(load_tokenizer(path))
    from mmh3turbo import generate

    def staged(*args, **kwargs):          # the peak of every stage: a slimmer one only moves the job's peak to the next
        print(*args, **kwargs)
        name = str(args[0]).split(":")[0] if args else ""
        if name in ("text", "denoise", "decode", "audio"):
            print(f"[videostudio] stage={name} peak_gib={peak[1]:.2f}", flush=True)
            peak[1] = 0.0

    generate.print = staged
    sys.argv = ["mmh3turbo", *sys.argv[1:]]
    generate.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
