#!/usr/bin/env python3
"""Stand-in for vs_runner.py in tests: same arguments, same output lines as mmh3turbo 0.1.0 (generate.py / denoise.py),
a tiny real mp4 made by ffmpeg.  FAKE_MODE=ok|fail  FAKE_STEP_SLEEP=<seconds per step>  FAKE_STEPS_LOG=<file to append argv to>."""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?")
ap.add_argument("-o", "--out", default="out")
ap.add_argument("-r", "--res", default="352p")
ap.add_argument("--width", type=int)
ap.add_argument("--height", type=int)
ap.add_argument("--seconds", type=float, default=2.0)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--first-frame")
ap.add_argument("--last-frame")
args = ap.parse_args()
if os.environ.get("FAKE_ARGV_LOG"):
    with open(os.environ["FAKE_ARGV_LOG"], "a") as handle:
        handle.write(repr(sys.argv[1:]) + "\n")
if os.environ.get("FAKE_ENV_LOG"):
    with open(os.environ["FAKE_ENV_LOG"], "a") as handle:
        handle.write(os.environ.get("VIDEOSTUDIO_LOW_RAM_CACHE_MIB", "unset") + "\n")
os.makedirs(args.out, exist_ok=True)
sleep = float(os.environ.get("FAKE_STEP_SLEEP", "0.02"))
print("text: (600, 5120) in 0.1s", flush=True)
if args.first_frame or args.last_frame:
    print("keyframe @ pixel frame 0: latent (24, 1, 22, 38)", flush=True)
print(f"{args.width or 608}x{args.height or 352} {args.seconds}s -> {int(args.seconds * 24) + 1} frames, latent (7, 11, 19), seq 1463 (padded 1472)", flush=True)
if os.environ.get("FAKE_MODE") == "fail":
    print("Traceback (most recent call last):\nRuntimeError: out of memory in the fake", file=sys.stderr, flush=True)
    sys.exit(1)
for i in range(1, args.steps + 1):
    time.sleep(sleep)
    print(f"  step {i}/{args.steps} sigma {1 - i / args.steps:.4f} {sleep:.1f}s  video std 0.999", flush=True)
print(f"denoise: {sleep:.2f} s/step x {args.steps} = {sleep * args.steps / 60:.1f} min", flush=True)
print("decode: 0.1s -> (49, 352, 608, 3)", flush=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x96:rate=24:duration=1",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", f"{args.out}/video.mp4"], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{args.out}/video.mp4", "-frames:v", "1", f"{args.out}/strip.png"], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{args.out}/video.mp4", "-vn", f"{args.out}/audio.wav"], check=True)
print("audio: 1.00s in 0.1s  peak 0.500 rms 0.1000", flush=True)
print(f"total 0.1 min -> {args.out}/video.mp4", flush=True)
print("[videostudio] footprint_peak_gib=1.23", flush=True)
