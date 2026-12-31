#!/usr/bin/env python3
"""Command-line channel to HaloVideoStudio, so Claude Code (or any script) can order videos by query.

Standard library only; run it with any python3. It starts the local server if it is not running.
Every command prints ONE JSON object on stdout (errors carry a `hint`); progress goes to stderr.

    videostudio.py gen  "a red fox runs through snow, handheld camera" [--res 352p] [--seconds 2] [--steps 12] [--seed N]
    videostudio.py i2v  "she turns and smiles" --first-frame photo.png [--last-frame end.png]
    videostudio.py wait <id>            # blocks at most 100 s per call: safe inside a 2-minute tool timeout; run it again
    videostudio.py job <id> | jobs | gallery [--limit N] | cancel <id> | status | presets
    videostudio.py stop                 # closes the program (the server exits)

Even the smallest clip takes minutes, so `gen`/`i2v` give the job id back after --timeout seconds (default 60) with
status "running"; keep calling `wait <id>` until status is done, error or cancelled. --no-wait returns at once.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("VIDEOSTUDIO_PORT", "8096"))
BASE = f"http://127.0.0.1:{PORT}"
WAIT_SLICE = 100

USAGE = """Usage (python3 videostudio.py):
  gen  "prompt" [--res 352p] [--seconds 2] [--steps 12] [--seed N] [--width W --height H] [--no-wait] [--timeout S] [--out FILE.mp4]
  i2v  "prompt" --first-frame a.png [--last-frame b.png] [same options]     image-to-video (frame 0 / last frame anchored)
  wait <id> [--timeout S] [--out FILE.mp4]     blocks at most 100 s per call; repeat until status is done / error / cancelled
  job <id> | jobs | gallery [--limit N] | cancel <id> | status | presets | stop
  models [list]                                the model with size, state and progress; `models download|cancel|delete minimax-h3` (delete = to the Trash)
Sizes: --res 256p 352p 480p 576p 704p 720p 768p 1080p square portrait vertical (or --width/--height, multiples of 32).
Provisional timing (the package author's Mac, 12 steps, 5 s clip): 352p ~3 min, 480p ~6, 704p ~21, 768p ~32 -- not measured here yet."""

HINTS = [
    ("not ready", "`models` shows whether the model is here and how far a download is. Ask the user before `models download minimax-h3`: about 43 GB to download, and its licence excludes the EU, the UK, South Korea and the USA."),
    ("large local model server", "A large local model server is running and this studio was told (VIDEOSTUDIO_BIG_PORTS) not to run beside it: close it first (video generation works once it is closed), then run the command again."),
    ("multiples of 32", "Use a preset (`presets`) or a width and height that are both multiples of 32 (1280x720 is invalid; 720p = 1280x704)."),
    ("prompt is required", "Describe subject, action, camera and light in one or two sentences. The scene in English (a Thai scene is refused); spoken words may be Thai: (S1) says: <d>[Thai] สวัสดีครับ</d>."),
    ("Unknown job", "List ids with `jobs` or `gallery`."),
    ("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้", "The server did not answer; see server.log in the program folder."),
]


def hint_for(error: str, server_hint: str = "") -> str:
    local = next((h for key, h in HINTS if key in (error or "")), "")
    return "\n\n".join(part for part in (server_hint, local, USAGE) if part)


def fail(message: str, server_hint: str = "") -> None:
    print(json.dumps({"status": "error", "error": message, "hint": hint_for(message, server_hint)}, ensure_ascii=False, indent=1))
    sys.exit(1)


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error: {message}\n\n{USAGE}\n")
        sys.exit(2)


def call(path: str, body: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        try:
            return json.load(exc)
        except ValueError:
            return {"ok": False, "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, OSError) as exc:
        return {"ok": False, "error": f"เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ({type(exc).__name__}: {str(getattr(exc, 'reason', exc))[:80]})"}


def server_up() -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", PORT)) == 0


def ensure_server() -> None:
    if server_up():
        return
    log = open(ROOT / "server.log", "ab")
    subprocess.Popen([str(ROOT / "start.sh"), "--no-browser"], stdout=log, stderr=log, start_new_session=True)
    for _ in range(60):
        if server_up():
            return
        time.sleep(0.5)
    fail("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ (the server did not start)")


def check(resp: dict) -> dict:
    if resp.get("ok") is False or resp.get("error") and "job" not in resp and "items" not in resp:
        fail(resp.get("error", "request failed"), resp.get("hint", ""))
    return resp


def data_url(path: str, label: str) -> str:
    file = Path(path).expanduser()
    if not file.is_file():
        fail(f"{label} not found: {path}")
    mime = mimetypes.guess_type(file.name)[0] or ""
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        fail(f"{label} must be a PNG, JPEG or WEBP file: {file.name}")
    return f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode()}"


def summary(job: dict, extra: dict | None = None) -> dict:
    out = {"status": job["status"], "id": job["id"], "stage": job.get("stage"), "message": job.get("message"),
           "percent": job.get("percent"), "step": job.get("step"), "steps": job.get("steps"), "eta_s": job.get("eta_s"),
           "params": job.get("params"), "mode": job.get("mode"), "warnings": job.get("warnings") or []}
    if job["status"] == "done":
        folder = Path(job["dir"])
        files = job.get("files") or {}
        out.update({"video": str(folder / files["video"]) if "video" in files else None,
                    "audio": str(folder / files["audio"]) if "audio" in files else None,
                    "preview": str(folder / files["preview"]) if "preview" in files else None,
                    "strip": str(folder / files["strip"]) if "strip" in files else None,
                    "footprint_peak_gib": job.get("footprint_peak_gib"), "denoise_minutes": job.get("denoise_minutes"),
                    "total_minutes": job.get("total_minutes")})
    elif job["status"] == "running":
        out["next"] = f"python3 {Path(__file__).resolve()} wait {job['id']}"
    elif job["status"] == "error":
        out["error"] = job.get("error")
        out["hint"] = hint_for(job.get("error") or "")
    if extra:
        out.update(extra)
    return out


def copy_out(result: dict, out: str | None) -> dict:
    if out and result.get("status") == "done" and result.get("video"):
        target = Path(out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result["video"], target)
        result["copied_to"] = str(target)
    return result


def wait_for(job_id: str, timeout: int, out: str | None, extra: dict | None = None) -> dict:
    deadline = time.monotonic() + min(max(timeout, 1), WAIT_SLICE)
    last = ""
    while True:
        resp = check(call(f"/api/jobs/{job_id}"))
        job = resp["job"]
        line = f"{job['status']} {job.get('stage')} {job.get('step') or 0}/{job.get('steps') or 0}"
        if line != last:
            sys.stderr.write(line + "\n")
            last = line
        if job["status"] in ("done", "error", "cancelled") or time.monotonic() >= deadline:
            return copy_out(summary(job, extra), out)
        time.sleep(2)


def submit(args, first: str | None, last: str | None) -> dict:
    ensure_server()
    body = {"prompt": args.prompt, "seconds": args.seconds, "steps": args.steps}
    for key in ("res", "width", "height", "seed"):
        if getattr(args, key, None) is not None:
            body[key] = getattr(args, key)
    if first:
        body["first_frame"] = data_url(first, "--first-frame")
    if last:
        body["last_frame"] = data_url(last, "--last-frame")
    resp = check(call("/api/jobs", body, timeout=120))
    extra = {"warnings": resp.get("warnings") or []}
    if args.no_wait:
        return summary(resp["job"], extra)
    return wait_for(resp["job"]["id"], args.timeout, args.out, extra)


def cmd_status(_args) -> dict:
    ensure_server()
    resp = check(call("/api/status"))
    model = resp["model"]
    out = {"status": "ok", "ready": resp["ready"], "busy": resp["busy"], "running_job": resp["running_job"], "queued": resp["queued"],
           "model": {k: model.get(k) for k in ("reason", "missing") if model.get(k)}, "defaults": resp["defaults"],
           "memory": resp["memory"], "license": resp["license"]}
    if resp["memory"]["warning"]:
        out["warning"] = resp["memory"]["warning"]
    if not resp["ready"]:
        out["hint"] = model.get("hint", "")
    return out


def main() -> None:
    parser = Parser(prog="videostudio.py", description="VideoStudio command channel", add_help=False)
    sub = parser.add_subparsers(dest="cmd")
    for name in ("gen", "i2v"):
        sp = sub.add_parser(name, add_help=False)
        sp.add_argument("prompt")
        sp.add_argument("--res")
        sp.add_argument("--width", type=int)
        sp.add_argument("--height", type=int)
        sp.add_argument("--seconds", type=float, default=2.0)
        sp.add_argument("--steps", type=int, default=12)
        sp.add_argument("--seed", type=int)
        sp.add_argument("--first-frame")
        sp.add_argument("--last-frame")
        sp.add_argument("--no-wait", action="store_true")
        sp.add_argument("--timeout", type=int, default=60)
        sp.add_argument("--out")
    wait = sub.add_parser("wait", add_help=False)
    wait.add_argument("id")
    wait.add_argument("--timeout", type=int, default=WAIT_SLICE)
    wait.add_argument("--out")
    for name in ("job", "cancel"):
        sub.add_parser(name, add_help=False).add_argument("id")
    for name in ("jobs", "status", "presets", "stop"):
        sub.add_parser(name, add_help=False)
    mod = sub.add_parser("models", add_help=False)
    mod.add_argument("action", nargs="?", default="list", choices=("list", "download", "cancel", "delete", "use"))
    mod.add_argument("id", nargs="?")
    gal = sub.add_parser("gallery", add_help=False)
    gal.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    if args.cmd == "models":
        ensure_server()
        result = {"status": "ok", **check(call("/api/models") if args.action == "list" else call("/api/models", {"action": args.action, "id": args.id or ""}))}
    elif args.cmd in ("gen", "i2v"):
        if args.cmd == "i2v" and not (args.first_frame or args.last_frame):
            fail("i2v needs --first-frame and/or --last-frame")
        if args.cmd == "gen" and (args.first_frame or args.last_frame):
            fail("gen is text-to-video; use i2v with --first-frame / --last-frame")
        result = submit(args, args.first_frame, args.last_frame)
    elif args.cmd == "wait":
        ensure_server()
        result = wait_for(args.id, args.timeout, args.out)
    elif args.cmd == "job":
        ensure_server()
        result = summary(check(call(f"/api/jobs/{args.id}"))["job"])
    elif args.cmd == "cancel":
        ensure_server()
        result = summary(check(call(f"/api/jobs/{args.id}/cancel", {}))["job"])
    elif args.cmd == "jobs":
        ensure_server()
        result = {"status": "ok", "jobs": [{k: j.get(k) for k in ("id", "status", "stage", "percent", "eta_s")} | {"prompt": j["params"]["prompt"][:80]}
                                             for j in check(call("/api/jobs"))["jobs"]]}
    elif args.cmd == "gallery":
        ensure_server()
        items = check(call("/api/gallery"))["items"][:max(1, args.limit)]
        result = {"status": "ok", "items": [{"id": j["id"], "prompt": j["params"]["prompt"][:80], "mode": j["mode"],
                                             "video": str(Path(j["dir"]) / "video.mp4") if "video" in (j.get("files") or {}) else None}
                                            for j in items]}
    elif args.cmd == "presets":
        ensure_server()
        result = {"status": "ok", "presets": check(call("/api/status"))["presets"]}
    elif args.cmd == "status":
        result = cmd_status(args)
    elif args.cmd == "stop":
        if not server_up():
            result = {"status": "stopped", "note": "VideoStudio was not running (no memory held)"}
        else:
            resp = call("/api/quit", {})
            if resp.get("ok"):
                for _ in range(20):
                    if not server_up():
                        break
                    time.sleep(0.3)
                result = {"status": "stopped", "note": "VideoStudio closed"}
            else:
                fail(resp.get("error", "could not stop"), resp.get("hint", ""))
    else:
        parser.error("choose a command")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if result.get("status") == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
