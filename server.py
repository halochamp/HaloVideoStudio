#!/usr/bin/env python3
"""VideoStudio: a local web UI + job queue for MiniMax-H3 video generation (mmh3turbo on Apple MLX).

Standard library only, binds to 127.0.0.1.  One subprocess per job (vs_runner.py in mmh3turbo_env): the DiT and the
VAE decoder take 6.5-14.5 GiB while it runs (22-31 without low-RAM mode) and the memory returns when the process exits.  No MLX in this process.

    python3 server.py            # http://127.0.0.1:8096

License: the MiniMax-H3 weights are under the minimax-h3-community-license-agreement (worldwide EXCEPT the EU, the UK,
South Korea and the USA; use or DISPLAY of the model or its outputs outside that territory is not authorized, IV.4).
The page says so; this program does not enforce it.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
from pathlib import Path
import queue
import random
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import idle_exit
import model_manager

IDLE = idle_exit.Idle()     # ends the server after 24 hours without use

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("VIDEOSTUDIO_PORT", "8096"))
OUT = Path(os.environ.get("VIDEOSTUDIO_OUT", ROOT / "outputs"))
UPLOADS = Path(os.environ.get("VIDEOSTUDIO_UPLOADS", ROOT / "uploads"))
STATIC = ROOT / "index.html"
STATIC_KINDS = {".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".webp": "image/webp"}      # the files in static/
PYTHON = Path(os.environ.get("VIDEOSTUDIO_PYTHON", ROOT / "mmh3turbo_env" / ".venv" / "bin" / "python"))
RUNNER = shlex.split(os.environ["VIDEOSTUDIO_RUNNER"]) if os.environ.get("VIDEOSTUDIO_RUNNER") else [str(PYTHON), str(ROOT / "vs_runner.py")]
SKIP_READY = os.environ.get("VIDEOSTUDIO_SKIP_READY") == "1"          # tests with a fake runner have no weights
# Optional memory guard: ports of other large local model servers (for example an LLM on :8085) that cannot share RAM with MiniMax-H3.
# Empty by default (no guard); set VIDEOSTUDIO_BIG_PORTS=8085,8080 to make a job wait until those ports are closed.
BIG_PORTS = [int(p) for p in os.environ.get("VIDEOSTUDIO_BIG_PORTS", "").split(",") if p.strip()]

# Copy of mmh3turbo.arch.PRESETS (name -> (height, width)): the server must not import MLX.  tests/test_presets.py
# compares it with `mmh3turbo --list-res` whenever the venv exists.
PRESETS = {
    "256p": (256, 448), "352p": (352, 608), "480p": (480, 864), "576p": (576, 1024), "704p": (704, 1216),
    "720p": (704, 1280), "768p": (768, 1376), "1080p": (1056, 1920), "square": (768, 768),
    "portrait": (1216, 704), "vertical": (1376, 768),
}
# The package author's own measurements (M5 Pro 51 GB, 12 steps, 5 s clip, minutes) -- NOT measured on this Mac yet.
AUTHOR_MINUTES_5S = {"352p": 3.3, "480p": 6.0, "704p": 21.0, "768p": 32.0}
AUTHOR_PEAK_GIB = {"352p": 22, "768p": 31}
# Measured on this Mac (M5, 48 GB, low-RAM mode, 12 steps); footprint_peak_gib is phys_footprint of the job.
MEASURED = {"352p": [{"seconds": 5.0, "minutes": 3.5, "peak_gib": 6.5}]}
DEFAULTS_FILE = ROOT / "defaults.json"
# memory_guard (only matters when VIDEOSTUDIO_BIG_PORTS names a port that is open): "refuse" (default: ask to close that server first, work starts once it is closed)
# or "warn" (run anyway and only warn)
DEFAULTS = {"res": "352p", "seconds": 5.0, "steps": 12, "memory_guard": "refuse", "low_ram": True}
# Low-RAM mode (the user asked for it 2026-11-15): vs_runner reads the weights from the SSD piece by piece (h3_stream.py: 23.1 -> 6.5 GiB
# at 352p, byte-identical output) and caps the MLX buffer cache at this many MiB.
# "low_ram": false in defaults.json turns it off.
LOW_RAM_CACHE_MIB = 128
if DEFAULTS_FILE.is_file():
    try:
        DEFAULTS.update(json.loads(DEFAULTS_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
# The model card says 4-15 s; 2 s and 5 s were measured here (352p 5 s = 3.2 min, 23.16 GiB), longer or larger canvases are not.
SECONDS_RANGE = (1.0, 15.0)
STEPS_RANGE = (1, 50)
SIZE_RANGE = (128, 2048)
MAX_PROMPT = 4000
# Measured 2026-11-15 on the real model: both Thai prompts (ลูกบอลสีแดง..., แมวสีส้ม...) produced clips unrelated to the text (a couple on a
# sofa, a sleeping man) while the English twin was exact, so a mostly-Thai prompt is refused instead of costing minutes of a wrong clip.
THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
THAI_REFUSE_SHARE = 0.3


# What a person in the clip says stands in <d>[Thai] ...</d> in its own language: H3 speaks Thai (docs/NOTES.md).
SPOKEN_RE = re.compile(r"<d>.*?</d>", re.S)
SPEECH_HINT = 'Only spoken words may be Thai, in this form: The man (S1) says: <d>[Thai] สวัสดีครับ</d>'


def thai_share(text: str) -> float:
    """Share of the letters that are Thai (0 for no letters), spoken lines left out."""
    text = SPOKEN_RE.sub(" ", text)
    letters = [c for c in text if c.isalpha() or THAI_RE.match(c)]
    return sum(1 for c in letters if THAI_RE.match(c)) / len(letters) if letters else 0.0
MAX_IMAGE_BYTES = 25 * 1024 * 1024
KEEP_JOBS = 300
IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

LICENSE_NOTE = ("MiniMax H3 community license: not usable in the EU, UK, South Korea or the USA, and the model's outputs "
                "must not be used or displayed outside the permitted territory (IV.4)")


class BadRequest(Exception):
    def __init__(self, message: str, hint: str = "", status: int = 400):
        super().__init__(message)
        self.message, self.hint, self.status = message, hint, status


# ── state ────────────────────────────────────────────────────────────────────
JOBS: dict[str, dict] = {}
LOCK = threading.RLock()
QUEUE: "queue.Queue[str]" = queue.Queue()
PROCS: dict[str, subprocess.Popen] = {}
CANCELLED: set[str] = set()

STEP_RE = re.compile(r"^\s*step (\d+)/(\d+) sigma ([\d.]+) ([\d.]+)s")
GEOM_RE = re.compile(r"^(\d+)x(\d+) ([\d.]+)s -> (\d+) frames")
TEXT_RE = re.compile(r"^text: .* in ([\d.]+)s")
FOOT_RE = re.compile(r"^\[videostudio\] footprint_peak_gib=([\d.]+)")
TOTAL_RE = re.compile(r"^total ([\d.]+) min")


def now() -> float:
    return time.time()


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((HOST, port)) == 0


def not_a_model_server(port: int) -> bool:
    """True when something else holds the port: it answers HTTP 404 on both /health and /v1/models (an unrelated local web server on
    :8080 used to block every order for good).  No answer, or any other answer, counts as a model server: one that is still loading
    does not answer yet and already holds the memory."""
    import urllib.error

    codes = []
    for path in ("/health", "/v1/models"):
        try:
            urllib.request.urlopen(f"http://{HOST}:{port}{path}", timeout=1.0).close()
            return False
        except urllib.error.HTTPError as exc:
            codes.append(exc.code)
        except (OSError, ValueError):
            return False
    return codes == [404, 404]


def model_name(port: int) -> str:
    """Name of the model a local server reports on /v1/models (e.g. Example-LLM-35B or Example-LLM-27B), '' if it does not say.
    mlx_vlm lists every cached model and marks the one in memory with "loaded": true (found 2026-11-16: the first entry was a 27B that
    was not loaded while a different one was); mlx_lm has no such field, so the first entry is used then."""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/v1/models", timeout=1.5) as resp:
            entries = json.load(resp)["data"]
        ident = str(next((e for e in entries if isinstance(e, dict) and e.get("loaded") is True), entries[0])["id"])
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""
    parts = [p for p in ident.replace("\\", "/").split("/") if p]
    name = next((p for p in reversed(parts) if re.search(r"\d+B", p, re.I)), parts[-1] if parts else "")
    return re.sub(r"^models--[^-]+--", "", name)[:80]


def big_models_up() -> list[dict]:
    return [{"port": port, "name": model_name(port)} for port in BIG_PORTS if port_open(port) and not not_a_model_server(port)]


def model_state() -> dict:
    """Ready only when the Python environment is there AND every file of the model is at its place with its exact size.  The package
    finds its files by size alone, so a half-downloaded one must never count."""
    if SKIP_READY:
        return {"ready": True, "reason": "skipped (test mode)"}
    hint = "Open Models on the page and press Download, or run: python3 videostudio.py models download minimax-h3"
    if not PYTHON.is_file() and not os.environ.get("VIDEOSTUDIO_RUNNER"):
        return {"ready": False, "reason": "runner_env_missing", "hint": f"The Python environment of MiniMax-H3 is not made yet ({PYTHON}). {hint}"}
    parts = model_manager.model_list.PARTS
    missing = [r["path"] for r in model_manager.rows(parts["minimax-h3"]) if not r["dest"].is_file() or r["dest"].stat().st_size != r["size"]]
    if not model_manager.ready(parts["h3-reader"]):
        missing.append("the prompt reader (made on this Mac after the download)")
    if missing:
        return {"ready": False, "reason": "model_not_installed", "missing": missing, "hint": f"MiniMax-H3 is not downloaded, or not completely. {hint}"}
    return {"ready": True, "reason": "ok"}


def memory_message(models: list[dict]) -> str:
    if not models:
        return ""
    names = ", ".join(f"{m['name'] or 'a model'} (:{m['port']})" for m in models)
    return (f"Close the large local model server first: {names} is running. MiniMax-H3 needs about 7-15 GiB of memory and "
            "this studio was told (VIDEOSTUDIO_BIG_PORTS) not to run beside that server. Close it "
            "(then run the command again); video generation works once it is closed.")


def status() -> dict:
    ready = model_state()
    with LOCK:
        busy = [j for j in JOBS.values() if j["status"] in ("queued", "running")]
    models = big_models_up()
    warn = memory_message(models)
    return {
        "ok": True, "ready": ready["ready"], "model": ready, "busy": bool(busy),
        "running_job": next((j["id"] for j in busy if j["status"] == "running"), None),
        "queued": sum(1 for j in busy if j["status"] == "queued"),
        "memory": {"big_model_up": bool(models), "models": models, "guard": DEFAULTS.get("memory_guard", "refuse"), "warning": warn,
                   "blocked": bool(models) and DEFAULTS.get("memory_guard", "refuse") == "refuse"},
        "defaults": {k: DEFAULTS[k] for k in ("res", "seconds", "steps")}, "low_ram": bool(DEFAULTS.get("low_ram", True)), "presets": {
            name: {"width": w, "height": h, "author_minutes_5s": AUTHOR_MINUTES_5S.get(name), "measured": MEASURED.get(name)} for name, (h, w) in PRESETS.items()},
        "license": LICENSE_NOTE, "port": PORT,
    }


# ── requests -> jobs ─────────────────────────────────────────────────────────
def save_image(data_url: str, label: str) -> Path:
    match = re.match(r"^data:(image/(?:png|jpeg|webp));base64,(.+)$", data_url or "", re.S)
    if not match:
        raise BadRequest(f"{label} must be a PNG, JPEG or WEBP image (data URL)", "Send the picture as a base64 data URL.")
    try:
        raw = base64.b64decode(match.group(2), validate=False)
    except (binascii.Error, ValueError):
        raise BadRequest(f"{label} is not valid base64") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise BadRequest(f"{label} must be between 1 byte and {MAX_IMAGE_BYTES // 2**20} MB")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{int(now() * 1000)}-{random.randrange(10**6):06d}{IMAGE_TYPES[match.group(1)]}"
    path.write_bytes(raw)
    return path


def parse_params(body: dict) -> dict:
    if not isinstance(body, dict):
        raise BadRequest("The request must be a JSON object")
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise BadRequest("A prompt is required", "Describe the clip: subject, action, camera, light, in English. " + SPEECH_HINT)
    if len(prompt) > MAX_PROMPT:
        raise BadRequest(f"The prompt is longer than {MAX_PROMPT} characters")
    if thai_share(prompt) >= THAI_REFUSE_SHARE:
        raise BadRequest("MiniMax-H3 does not follow a scene written in Thai: write the scene in English",
                         "Measured here: Thai prompts gave clips unrelated to the text, the English twin was exact. "
                         "Translate the description to English (subject, action, camera, light) and send it again. " + SPEECH_HINT)
    res = str(body.get("res") or "").strip().casefold() or None
    width, height = body.get("width"), body.get("height")
    if res and res not in PRESETS:
        raise BadRequest(f"Unknown size preset '{res}'", "Presets: " + ", ".join(PRESETS))
    if (width is None) != (height is None):
        raise BadRequest("Give both width and height, or neither")
    if width is not None:
        try:
            width, height = int(width), int(height)
        except (TypeError, ValueError):
            raise BadRequest("width and height must be whole numbers") from None
        if width % 32 or height % 32 or not (SIZE_RANGE[0] <= width <= SIZE_RANGE[1]) or not (SIZE_RANGE[0] <= height <= SIZE_RANGE[1]):
            raise BadRequest(f"width and height must be multiples of 32 between {SIZE_RANGE[0]} and {SIZE_RANGE[1]}",
                             "1280x720 is not valid; the nearest valid canvas is 1280x704 (the 720p preset).")
        res = None
    elif not res:
        res = DEFAULTS["res"]
    try:
        seconds = float(body.get("seconds", DEFAULTS["seconds"]))
        steps = int(body.get("steps", DEFAULTS["steps"]))
    except (TypeError, ValueError):
        raise BadRequest("seconds must be a number and steps a whole number") from None
    if not SECONDS_RANGE[0] <= seconds <= SECONDS_RANGE[1]:
        raise BadRequest(f"seconds must be between {SECONDS_RANGE[0]} and {SECONDS_RANGE[1]} (the model card says 4-15 s; 2-5 s were measured here)")
    if not STEPS_RANGE[0] <= steps <= STEPS_RANGE[1]:
        raise BadRequest(f"steps must be between {STEPS_RANGE[0]} and {STEPS_RANGE[1]}", "12 is the package default (4 and 8 lose quality).")
    seed = body.get("seed")
    try:
        seed = int(seed) if seed not in (None, "") else random.randrange(2**31)
    except (TypeError, ValueError):
        raise BadRequest("seed must be a whole number or empty") from None
    if seed < 0:
        raise BadRequest("seed must not be negative")
    params = {"prompt": prompt, "res": res, "width": width, "height": height, "seconds": seconds, "steps": steps, "seed": seed}
    for key in ("first_frame", "last_frame"):
        if body.get(key):
            params[key] = str(save_image(body[key], key.replace("_", " ")))
    return params


def build_command(job: dict, outdir: Path) -> list[str]:
    p = job["params"]
    cmd = [*RUNNER, p["prompt"], "-o", str(outdir), "--seconds", str(p["seconds"]), "--steps", str(p["steps"]), "--seed", str(p["seed"])]
    if p.get("res"):
        cmd += ["-r", p["res"]]
    else:
        cmd += ["--width", str(p["width"]), "--height", str(p["height"])]
    if p.get("first_frame"):
        cmd += ["--first-frame", p["first_frame"]]
    if p.get("last_frame"):
        cmd += ["--last-frame", p["last_frame"]]
    return cmd


def public_job(job: dict) -> dict:
    keep = ("id", "status", "stage", "message", "created", "started", "finished", "step", "steps", "eta_s", "percent", "frames",
            "warnings", "error", "footprint_peak_gib", "denoise_minutes", "total_minutes", "files", "returncode")
    out = {k: job.get(k) for k in keep}
    params = dict(job["params"])
    for key in ("first_frame", "last_frame"):
        if key in params:
            params[key] = True  # the path is internal
    out["params"] = params
    out["mode"] = "i2v" if params.get("first_frame") or params.get("last_frame") else "t2v"
    out["dir"] = str(OUT / job["id"])  # the CLI must not guess where the server keeps outputs
    return out


def create_job(params: dict) -> dict:
    guard = DEFAULTS.get("memory_guard", "refuse")
    warning = memory_message(big_models_up())
    if warning and guard == "refuse":
        raise BadRequest("A large local model server is running: close it first", warning, status=409)
    ready = model_state()
    if not ready["ready"]:
        raise BadRequest("The MiniMax-H3 model is not ready", ready.get("hint", ""), status=503)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    job_id = f"v-{stamp}-{random.randrange(16**4):04x}"
    if thai_share(params["prompt"]) > 0:
        extra = "The scene has Thai words; MiniMax-H3 follows English, so those words may be ignored. " + SPEECH_HINT
        warning = f"{warning} {extra}".strip() if warning else extra
    job = {"id": job_id, "status": "queued", "stage": "queued", "message": "Waiting in the queue", "params": params,
           "created": now(), "started": None, "finished": None, "step": 0, "steps": params["steps"], "eta_s": None,
           "percent": 0, "frames": None, "warnings": [warning] if warning else [], "error": None, "files": {},
           "footprint_peak_gib": None, "denoise_minutes": None, "total_minutes": None, "returncode": None, "step_times": []}
    with LOCK:
        JOBS[job_id] = job
    save_job(job)
    QUEUE.put(job_id)
    prune_jobs()
    return job


def save_job(job: dict) -> None:
    folder = OUT / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "job.json.tmp"
    tmp.write_text(json.dumps({k: v for k, v in job.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / "job.json")


def prune_jobs() -> None:
    with LOCK:
        finished = sorted((j for j in JOBS.values() if j["status"] not in ("queued", "running")), key=lambda j: j["created"])
        for job in finished[:-KEEP_JOBS] if len(finished) > KEEP_JOBS else []:
            JOBS.pop(job["id"], None)


def update(job: dict, **changes) -> None:
    with LOCK:
        job.update(changes)


def handle_line(job: dict, line: str) -> None:
    """Turn one line of mmh3turbo's output into job progress (formats read from mmh3turbo 0.1.0 generate.py/denoise.py)."""
    text = line.rstrip()
    if not text:
        return
    if match := STEP_RE.match(text):
        step, total, seconds = int(match.group(1)), int(match.group(2)), float(match.group(4))
        times = job["step_times"] + [seconds]
        remaining = (total - step) * statistics.median(times)
        update(job, stage="denoise", step=step, steps=total, step_times=times, eta_s=int(remaining),
               percent=round(8 + 82 * step / total, 1), message=f"Denoising step {step}/{total}")
    elif match := GEOM_RE.match(text):
        update(job, stage="denoise", frames=int(match.group(4)), message=f"Denoising {match.group(1)}x{match.group(2)}, {match.group(4)} frames",
               percent=8)
    elif TEXT_RE.match(text):
        update(job, stage="loading", message="Loading the video model", percent=6)
    elif text.startswith("keyframe @"):
        update(job, stage="keyframes", message="Encoding the first/last frame", percent=5)
    elif text.startswith("denoise:"):
        minutes = re.search(r"= ([\d.]+) min", text)
        update(job, stage="decode", message="Decoding the video", percent=92, denoise_minutes=float(minutes.group(1)) if minutes else None, eta_s=None)
    elif text.startswith("decode:"):
        update(job, stage="audio", message="Decoding the soundtrack", percent=96)
    elif text.startswith("audio:"):
        update(job, stage="mux", message="Writing the mp4", percent=98)
    elif match := TOTAL_RE.match(text):
        update(job, total_minutes=float(match.group(1)))
    elif match := FOOT_RE.match(text):
        update(job, footprint_peak_gib=float(match.group(1)))
    elif "[videostudio] ERROR" in text:
        update(job, error=text.split("ERROR", 1)[1].strip())
    elif "downloading" in text.lower():
        update(job, warnings=job["warnings"] + ["The runner tried to download something (HF_HUB_OFFLINE should prevent it): " + text[:160]])


def collect_files(job: dict, outdir: Path) -> dict:
    names = {"video": "video.mp4", "audio": "audio.wav", "preview": "preview.gif", "strip": "strip.png", "log": "run.log"}
    return {key: name for key, name in names.items() if (outdir / name).is_file()}


def run_job(job_id: str) -> None:
    with LOCK:
        job = JOBS.get(job_id)
    if job is None or job["status"] != "queued":
        return
    outdir = OUT / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    # a job may have waited in the queue while the user started the big model again: look again before the work starts
    blocked = memory_message(big_models_up()) if DEFAULTS.get("memory_guard", "refuse") == "refuse" else ""
    if blocked:
        update(job, status="error", stage="error", message="Failed", error=blocked, finished=now())
        save_job(job)
        return
    update(job, status="running", stage="starting", message="Starting the runner", started=now(), percent=2)
    save_job(job)
    log = open(outdir / "run.log", "w", encoding="utf-8")
    tail: list[str] = []
    try:
        proc = subprocess.Popen(build_command(job, outdir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
                                                             "VIDEOSTUDIO_LOW_RAM_CACHE_MIB": str(LOW_RAM_CACHE_MIB if DEFAULTS.get("low_ram", True) else 0),
                                                             "PATH": "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")})
    except OSError as exc:
        update(job, status="error", stage="error", error=f"Could not start the runner: {exc}", finished=now())
        log.close()
        save_job(job)
        return
    with LOCK:
        PROCS[job_id] = proc
    assert proc.stdout
    try:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail = (tail + [line.rstrip()])[-12:]
            handle_line(job, line)
        code = proc.wait()
    finally:
        proc.stdout.close()  # one pipe per job: leaving it open leaks a descriptor every job in a long-lived server
        log.close()
    with LOCK:
        PROCS.pop(job_id, None)
        cancelled = job_id in CANCELLED
        CANCELLED.discard(job_id)
    files = collect_files(job, outdir)
    if cancelled:
        update(job, status="cancelled", stage="cancelled", message="Cancelled", eta_s=None, returncode=code, finished=now(), files=files)
    elif code == 0 and "video" in files:
        update(job, status="done", stage="done", message="Done", percent=100, eta_s=None, returncode=code, finished=now(), files=files)
    elif code == 0:
        update(job, status="done", stage="done", message="Done (no mp4: ffmpeg is missing, frames and audio.wav were written)",
               percent=100, eta_s=None, returncode=code, finished=now(), files=files)
    else:
        reason = job.get("error") or next((t for t in reversed(tail) if t.strip()), "the runner stopped without a message")
        update(job, status="error", stage="error", message="Failed", error=f"{reason} (exit {code}; see {outdir / 'run.log'})",
               eta_s=None, returncode=code, finished=now(), files=files)
    save_job(job)


def cancel_job(job_id: str) -> dict:
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise BadRequest("Unknown job", status=404)
        if job["status"] == "queued":
            job.update(status="cancelled", stage="cancelled", message="Cancelled", finished=now())
            save_job(job)
            return job
        proc = PROCS.get(job_id)
        if job["status"] != "running" or proc is None:
            return job
        CANCELLED.add(job_id)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return job

    def hard_kill() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    threading.Timer(8.0, hard_kill).start()
    return job


def worker() -> None:
    while True:
        job_id = QUEUE.get()
        try:
            run_job(job_id)
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the queue
            with LOCK:
                job = JOBS.get(job_id)
            if job:
                update(job, status="error", stage="error", error=f"Internal error: {type(exc).__name__}: {exc}", finished=now())
                save_job(job)


def load_saved_jobs() -> None:
    """The gallery lives in outputs/<id>/job.json; a job that was running when the server died is marked failed."""
    if not OUT.is_dir():
        return
    for folder in sorted(OUT.iterdir()):
        try:
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if job.get("status") in ("queued", "running"):
            job.update(status="error", stage="error", message="Failed", error="The server stopped while this job was running", finished=now())
            (folder / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        job.setdefault("step_times", [])
        JOBS[job["id"]] = job


def purge_uploads(max_age_hours: float = 24) -> None:
    if not UPLOADS.is_dir():
        return
    cutoff = now() - max_age_hours * 3600
    for path in UPLOADS.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def gallery(limit: int = 60) -> list[dict]:
    with LOCK:
        jobs = sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)
    return [public_job(j) for j in jobs if j["status"] == "done"][:limit]


# ── HTTP ─────────────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    server_version = "VideoStudio"

    def log_message(self, fmt, *args) -> None:  # noqa: D401 - keep the console quiet
        pass

    def send_json(self, payload, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def send_error_json(self, exc: BadRequest) -> None:
        self.send_json({"ok": False, "error": exc.message, "hint": exc.hint}, exc.status)

    def read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 2 * MAX_IMAGE_BYTES * 4 // 3 + 4096:
            raise BadRequest("The request is too large", status=413)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise BadRequest("The request body is not valid JSON") from None

    def send_file(self, path: Path) -> None:
        try:
            size = path.stat().st_size
        except OSError:
            self.send_json({"ok": False, "error": "Not found"}, 404)
            return
        kinds = {".mp4": "video/mp4", ".png": "image/png", ".gif": "image/gif", ".wav": "audio/wav", ".log": "text/plain; charset=utf-8"}
        start, end = 0, size - 1
        status = 200
        match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", kinds.get(path.suffix, "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as handle:
                handle.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = handle.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        try:
            if path in ("/", "/index.html"):
                IDLE.used()
                raw = STATIC.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif (kind := STATIC_KINDS.get(Path(path).suffix)) and path == f"/static/{Path(path).name}" and (ROOT / path[1:]).is_file():
                raw = (ROOT / path[1:]).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/status":
                self.send_json(status())
            elif path == "/models.js":
                raw = (ROOT / "models.js").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/models":
                self.send_json(model_manager.overview())
            elif path == "/api/jobs":
                with LOCK:
                    jobs = sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)[:60]
                self.send_json({"ok": True, "jobs": [public_job(j) for j in jobs]})
            elif path.startswith("/api/jobs/"):
                with LOCK:
                    job = JOBS.get(path.split("/")[3])
                if job is None:
                    raise BadRequest("Unknown job", "Use `videostudio.py jobs` or `gallery` to list job ids.", 404)
                self.send_json({"ok": True, "job": public_job(job)})
            elif path == "/api/gallery":
                self.send_json({"ok": True, "items": gallery()})
            elif path.startswith("/files/"):
                parts = path.split("/")
                if len(parts) != 4 or not re.fullmatch(r"v-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}", parts[2]) \
                        or parts[3] not in ("video.mp4", "audio.wav", "preview.gif", "strip.png", "run.log"):
                    raise BadRequest("Not found", status=404)
                self.send_file(OUT / parts[2] / parts[3])
            else:
                raise BadRequest("Not found", status=404)
        except BadRequest as exc:
            self.send_error_json(exc)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:
        IDLE.used()
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/jobs":
                job = create_job(parse_params(self.read_body()))
                self.send_json({"ok": True, "job": public_job(job), "warnings": job["warnings"]})
            elif re.fullmatch(r"/api/jobs/[^/]+/cancel", path):
                self.send_json({"ok": True, "job": public_job(cancel_job(path.split("/")[3]))})
            elif path == "/api/models":
                body = self.read_body()
                if not model_manager.own_page(self.headers):
                    raise BadRequest("Refused: this order came from another page", status=403)
                with LOCK:
                    busy = any(j["status"] in ("queued", "running") for j in JOBS.values())
                answer = model_manager.request(body, busy=busy)
                self.send_json(answer, 200 if answer["ok"] else 409)
            elif path == "/api/quit":
                with LOCK:
                    busy = any(j["status"] == "running" for j in JOBS.values())
                if busy and not self.read_body().get("force"):
                    raise BadRequest("A job is running", "Cancel it first or send {\"force\": true}.", 409)
                self.send_json({"ok": True})
                threading.Timer(0.3, lambda: os._exit(0)).start()
            else:
                raise BadRequest("Not found", status=404)
        except BadRequest as exc:
            self.send_error_json(exc)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


class LocalServer(ThreadingHTTPServer):
    """ThreadingHTTPServer without the host-name lookup: its server_bind() calls socket.getfqdn(), a network (DNS) lookup that can take
    half a minute with a slow resolver; the studio talks to 127.0.0.1 and needs no name."""

    request_queue_size = 128      # a page asks for many files at once; with the usual 5 some were refused and a button was missing

    def server_bind(self) -> None:
        import socketserver

        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    load_saved_jobs()
    purge_uploads()
    threading.Thread(target=worker, daemon=True, name="video-worker").start()
    print(f"HaloVideoStudio at http://{HOST}:{PORT}  (outputs: {OUT})", flush=True)
    server = LocalServer((HOST, PORT), Handler)
    IDLE.watch(server, lambda: any(j["status"] in ("queued", "running") for j in list(JOBS.values())))
    server.serve_forever()


if __name__ == "__main__":
    main()
