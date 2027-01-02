"""VideoStudio tests: the real server code + CLI against a fake runner (no weights, no GPU, no network).

    python3 tests/test_videostudio.py          (from the program folder, any python3 >= 3.10)
"""
from __future__ import annotations

import shlex

import base64
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
TMP = tempfile.TemporaryDirectory(prefix="videostudio-test-")
T = Path(TMP.name)
FAKE = shlex.join([sys.executable, str(ROOT / 'tests' / 'fake_runner.py')])   # quoted: the folder may contain spaces
os.environ.update({
    "VIDEOSTUDIO_OUT": str(T / "outputs"), "VIDEOSTUDIO_UPLOADS": str(T / "uploads"), "VIDEOSTUDIO_RUNNER": FAKE,
    "VIDEOSTUDIO_SKIP_READY": "1", "VIDEOSTUDIO_BIG_PORTS": "1",   # port 1: nothing listens, so no big model is "running" by default
    "FAKE_ARGV_LOG": str(T / "argv.log"), "FAKE_ENV_LOG": str(T / "env.log"),
})
sys.path.insert(0, str(ROOT))
import server  # noqa: E402  (reads its configuration from the environment above)

PNG = base64.b64encode(bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc00000030101004a0e6d1d0000000049454e44ae426082")).decode()
PNG_URL = f"data:image/png;base64,{PNG}"

httpd = server.ThreadingHTTPServer((server.HOST, 0), server.Handler)
BASE = f"http://127.0.0.1:{httpd.server_address[1]}"
threading.Thread(target=httpd.serve_forever, daemon=True).start()
threading.Thread(target=server.worker, daemon=True).start()


def api(path: str, body: dict | None = None, headers: dict | None = None):
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp) if resp.headers["Content-Type"].startswith("application/json") else resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def wait_done(job_id: str, timeout: float = 60) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        job = api(f"/api/jobs/{job_id}")[1]["job"]
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def submit(**body):
    body.setdefault("prompt", "a red fox runs through snow")
    return api("/api/jobs", body)


class JobTests(unittest.TestCase):
    def test_happy_path_makes_a_playable_mp4_with_progress_and_footprint(self) -> None:
        code, resp = submit(res="352p", seconds=2, steps=5, seed=7)
        self.assertEqual(code, 200, resp)
        job = wait_done(resp["job"]["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual((job["step"], job["steps"], job["percent"]), (5, 5, 100))
        self.assertEqual(job["footprint_peak_gib"], 1.23)
        self.assertEqual(job["frames"], 49)
        self.assertEqual(job["params"]["seed"], 7)
        self.assertEqual(set(job["files"]), {"video", "audio", "preview", "strip", "log"} - {"preview"})
        status, body = api(f"/files/{job['id']}/video.mp4")
        self.assertEqual(status, 200)
        self.assertEqual(body[4:8], b"ftyp", "a real mp4")
        req = urllib.request.Request(BASE + f"/files/{job['id']}/video.mp4", headers={"Range": "bytes=0-99"})
        with urllib.request.urlopen(req) as part:
            self.assertEqual(part.status, 206)
            self.assertTrue(part.headers["Content-Range"].startswith("bytes 0-99/"))
            self.assertEqual(len(part.read()), 100)

    def test_low_ram_cache_limit_reaches_the_runner_and_can_be_switched_off(self) -> None:
        (T / "env.log").write_text("")
        wait_done(submit(steps=1)[1]["job"]["id"])
        self.assertEqual((T / "env.log").read_text().split(), [str(server.LOW_RAM_CACHE_MIB)])
        self.assertTrue(server.status()["low_ram"])
        with mock.patch.dict(server.DEFAULTS, {"low_ram": False}):
            wait_done(submit(steps=1)[1]["job"]["id"])
            self.assertFalse(server.status()["low_ram"])
        self.assertEqual((T / "env.log").read_text().split(), [str(server.LOW_RAM_CACHE_MIB), "0"])

    def test_seed_is_random_and_recorded_when_not_given(self) -> None:
        _, a = submit(steps=1)
        _, b = submit(steps=1)
        for resp in (a, b):
            wait_done(resp["job"]["id"])
        self.assertIsInstance(a["job"]["params"]["seed"], int)
        self.assertNotEqual(a["job"]["params"]["seed"], b["job"]["params"]["seed"])

    def test_the_runner_gets_the_right_arguments_and_i2v_uploads_the_frames(self) -> None:
        (T / "argv.log").write_text("")
        _, resp = submit(width=640, height=384, seconds=3.5, steps=3, seed=9, first_frame=PNG_URL, last_frame=PNG_URL)
        job = wait_done(resp["job"]["id"])
        self.assertEqual((job["status"], job["mode"]), ("done", "i2v"))
        self.assertIs(job["params"]["first_frame"], True, "the upload path is internal")
        argv = eval((T / "argv.log").read_text().splitlines()[-1])
        for flag, value in (("--width", "640"), ("--height", "384"), ("--seconds", "3.5"), ("--steps", "3"), ("--seed", "9")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertNotIn("-r", argv)
        self.assertTrue(Path(argv[argv.index("--first-frame") + 1]).is_file())
        self.assertTrue(Path(argv[argv.index("--last-frame") + 1]).is_file())

    def test_failure_reports_the_reason_and_keeps_the_log(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_MODE": "fail"}):
            _, resp = submit(steps=2)
            job = wait_done(resp["job"]["id"])
        self.assertEqual(job["status"], "error")
        self.assertIn("out of memory", job["error"])
        self.assertIn("exit 1", job["error"])
        self.assertIn("log", job["files"])

    def test_cancel_kills_the_runner_process_group(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_STEP_SLEEP": "0.5"}):
            _, resp = submit(steps=40)
            job_id = resp["job"]["id"]
            for _ in range(100):
                if api(f"/api/jobs/{job_id}")[1]["job"]["step"] >= 1:
                    break
                time.sleep(0.1)
            self.assertEqual(api(f"/api/jobs/{job_id}/cancel", {})[0], 200)
            job = wait_done(job_id, 20)
        self.assertEqual(job["status"], "cancelled")
        self.assertNotIn(job_id, server.PROCS)

    def test_a_queued_job_can_be_cancelled_and_jobs_run_one_at_a_time(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_STEP_SLEEP": "0.2"}):
            _, first = submit(steps=6)
            _, second = submit(steps=6)
            _, third = submit(steps=1)
            self.assertEqual(api(f"/api/jobs/{third['job']['id']}/cancel", {})[1]["job"]["status"], "cancelled")
            running = [j for j in api("/api/jobs")[1]["jobs"] if j["status"] == "running"]
            self.assertLessEqual(len(running), 1)
            self.assertEqual(wait_done(first["job"]["id"])["status"], "done")
            self.assertEqual(wait_done(second["job"]["id"])["status"], "done")

    def test_gallery_lists_only_finished_videos_newest_first(self) -> None:
        _, resp = submit(steps=1)
        wait_done(resp["job"]["id"])
        items = api("/api/gallery")[1]["items"]
        self.assertTrue(items and all(i["status"] == "done" for i in items))
        self.assertEqual(items[0]["id"], resp["job"]["id"])


class ValidationTests(unittest.TestCase):
    def assert_rejected(self, expect: str, **body) -> dict:
        code, resp = submit(**body)
        self.assertEqual(code, 400, resp)
        self.assertFalse(resp["ok"])
        self.assertIn(expect, resp["error"])
        return resp

    def test_bad_requests_say_what_is_wrong(self) -> None:
        self.assertIn("English", self.assert_rejected("prompt is required", prompt="  ")["hint"])
        self.assert_rejected("Unknown size preset", res="8k")
        self.assert_rejected("multiples of 32", width=1280, height=720)
        self.assert_rejected("both width and height", width=640)
        self.assert_rejected("seconds must be between", seconds=0)
        self.assert_rejected("seconds must be between", seconds=500)
        self.assert_rejected("steps must be between", steps=0)
        self.assert_rejected("seed must not be negative", seed=-1)
        self.assert_rejected("seed must be a whole number", seed="abc")
        self.assert_rejected("first frame must be a PNG", first_frame="data:text/plain;base64,AAAA")
        self.assert_rejected("longer than", prompt="x" * (server.MAX_PROMPT + 1))

    def test_a_mostly_thai_prompt_is_refused_but_a_few_thai_words_only_warn(self) -> None:
        status, resp = submit(prompt="ลูกบอลสีแดงกลิ้งไปบนพื้นไม้")
        self.assertEqual(status, 400)
        self.assertIn("English", resp["error"])
        self.assertIn("English", resp["hint"])
        status, resp = submit(prompt="a red ball rolling on a wooden floor, ไม้", steps=1)
        self.assertEqual(status, 200)
        self.assertTrue(any("Thai" in w for w in resp["warnings"]))
        wait_done(resp["job"]["id"])
        status, resp = submit(prompt="a red ball rolling on a wooden floor", steps=1)
        self.assertEqual((status, resp["warnings"]), (200, []))
        wait_done(resp["job"]["id"])

    def test_thai_speech_is_welcome_but_a_thai_scene_around_it_is_not(self) -> None:
        said = "<d>[Thai] สวัสดีครับ วันนี้อากาศดีมาก\nไปเดินเล่นด้วยกันไหมครับ?</d>"
        status, resp = submit(prompt=f"A man in a park (S1) says: {said}", steps=1)
        self.assertEqual((status, resp["warnings"]), (200, []))
        self.assertIn(said, resp["job"]["params"]["prompt"])
        wait_done(resp["job"]["id"])
        status, resp = submit(prompt=f"ผู้ชายยืนอยู่ในสวนสาธารณะตอนเช้า {said}")
        self.assertEqual(status, 400)
        self.assertIn("<d>[Thai]", resp["hint"])

    def test_the_tokens_for_speech_get_the_ids_of_the_model(self) -> None:
        import vs_runner

        class Tokenizer:
            def __init__(self, first: int) -> None:
                self.ids, self.first = {}, first

            def token_to_id(self, token: str):
                return self.ids.get(token)

            def add_special_tokens(self, tokens) -> None:
                self.ids.update({t: self.first + i for i, t in enumerate(tokens)})

        fake = mock.MagicMock(AddedToken=lambda t, **_k: t)
        with mock.patch.dict(sys.modules, {"tokenizers": fake}):
            ids = vs_runner.add_h3_tokens(Tokenizer(151669)).ids
            self.assertEqual((ids["<d>"], ids["</d>"], ids["<|caption_end|>"]), (151669, 151670, 151675))
            with self.assertRaises(SystemExit):
                vs_runner.add_h3_tokens(Tokenizer(151000))

    def test_720p_hint_names_the_valid_canvas(self) -> None:
        self.assertIn("1280x704", self.assert_rejected("multiples of 32", width=1280, height=720)["hint"])

    def test_unknown_job_and_path_traversal(self) -> None:
        self.assertEqual(api("/api/jobs/v-nope")[0], 404)
        for path in ("/files/../../etc/passwd", "/files/v-20260101-000000-abcd/../../x", "/files/v-20260101-000000-abcd/job.json",
                     "/files/%2e%2e/%2e%2e/etc/passwd", "/nothing"):
            code = api(path)[0]
            self.assertEqual(code, 404, path)


class RunnerLowRamTests(unittest.TestCase):
    """vs_runner needs MLX, so stubs stand in for mlx.core and h3_stream: only the two calls are checked here."""

    @staticmethod
    def _runner():
        import importlib.util
        spec = importlib.util.spec_from_file_location("vs_runner_under_test", ROOT / "vs_runner.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_cache_limit_is_set_in_bytes_only_when_the_env_asks_for_it(self) -> None:
        runner, calls = self._runner(), []
        stub = mock.Mock(set_cache_limit=calls.append)
        streamed = mock.Mock()
        for value, expected in (("512", [512 * 2 ** 20]), ("0", []), ("", []), ("junk", []), (None, [])):
            calls.clear()
            streamed.reset_mock()
            env = {} if value is None else {"VIDEOSTUDIO_LOW_RAM_CACHE_MIB": value}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.dict(sys.modules, {"h3_stream": streamed}):
                if value is None:
                    os.environ.pop("VIDEOSTUDIO_LOW_RAM_CACHE_MIB", None)
                runner._apply_low_ram(stub)
            self.assertEqual(calls, expected, value)
            self.assertEqual(streamed.install.call_count, len(expected), value)     # the weights are streamed in the same mode


class LineParserTests(unittest.TestCase):
    def fresh(self) -> dict:
        return {"step_times": [], "warnings": [], "percent": 0, "step": 0, "steps": 12}

    def test_every_stage_line_of_mmh3turbo_0_1_0_is_understood(self) -> None:
        job = self.fresh()
        feed = lambda text: server.handle_line(job, text)
        feed("text: (88, 5376) in 3.3s")
        self.assertEqual(job["stage"], "loading")
        feed("608x352 2.0s -> 49 frames, latent (7, 22, 38), seq 5852 (padded 5888)")
        self.assertEqual((job["stage"], job["frames"]), ("denoise", 49))
        for i, t in enumerate((10.0, 12.0, 11.0), 1):
            feed(f"  step {i}/12 sigma {1 - i / 12:.4f} {t}s  video std 0.999")
        self.assertEqual((job["step"], job["steps"]), (3, 12))
        self.assertEqual(job["eta_s"], int(9 * 11.0), "remaining steps x the median step time")
        self.assertAlmostEqual(job["percent"], 8 + 82 * 3 / 12)
        feed("denoise: 11.00 s/step x 12 = 2.2 min")
        self.assertEqual((job["stage"], job["denoise_minutes"], job["eta_s"]), ("decode", 2.2, None))
        feed("decode: 5.0s -> (49, 352, 608, 3)")
        self.assertEqual(job["stage"], "audio")
        feed("audio: 2.00s in 1.0s  peak 0.5 rms 0.1")
        self.assertEqual(job["stage"], "mux")
        feed("total 3.1 min -> out/video.mp4")
        self.assertEqual(job["total_minutes"], 3.1)
        feed("[videostudio] footprint_peak_gib=23.45")
        self.assertEqual(job["footprint_peak_gib"], 23.45)

    def test_a_download_attempt_and_a_version_error_are_surfaced(self) -> None:
        job = self.fresh()
        server.handle_line(job, "downloading the text tower (X.gguf, 7.9 GB) ...")
        self.assertTrue(job["warnings"])
        server.handle_line(job, "[videostudio] ERROR mmh3turbo 0.2.0 installed, 0.1.0 was audited")
        self.assertIn("0.2.0", job["error"])


class ReadinessAndMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(dir=T))
        self.big = self.dir / "big.bin"
        self.manifest = self.dir / "manifest.txt"
        self.manifest.write_text(f"repo/x@abc|big.bin|10|-|{self.big}\n")
        self.reader = self.dir / "reader"
        self.reader.touch()
        for patcher in (mock.patch.object(server, "SKIP_READY", False),
                        mock.patch.dict(server.model_manager.model_list.PARTS["minimax-h3"], {"manifest": str(self.manifest)}),
                        mock.patch.dict(server.model_manager.model_list.PARTS["h3-reader"], {"check": [str(self.reader)]})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_not_ready_says_how_to_get_the_model(self) -> None:
        code, resp = submit()
        self.assertEqual(code, 503)
        self.assertIn("models download minimax-h3", resp["hint"])
        self.big.write_bytes(b"x" * 10)
        self.assertTrue(server.model_state()["ready"])
        self.reader.unlink()
        self.assertIn("prompt reader", server.model_state()["missing"][0])

    def test_a_part_file_or_a_wrong_size_never_counts(self) -> None:
        (self.dir / "big.bin.part").write_bytes(b"x" * 10)
        self.assertFalse(server.model_state()["ready"])
        self.big.write_bytes(b"x" * 9)
        self.assertEqual(server.model_state()["missing"], ["big.bin"])
        self.assertEqual(api("/api/status")[1]["model"]["reason"], "model_not_installed")

    def test_the_page_sees_the_model_and_other_sites_are_refused(self) -> None:
        self.assertEqual([m["id"] for m in api("/api/models")[1]["models"]], ["minimax-h3"])
        self.assertEqual(api("/api/models", {"action": "delete", "id": "nothing"})[0], 409)
        self.assertFalse(server.model_manager.own_page({"Host": "127.0.0.1:8096", "Origin": "https://example.org"}))


class _ModelHandler(server.BaseHTTPRequestHandler):
    model_id = "/Users/x/.cache/huggingface/hub/models--someorg--Example-LLM-27B-4bit/snapshots/c3417cd3"
    entries: list | None = None  # a full /v1/models "data" list; default = one entry with model_id

    def do_GET(self) -> None:
        raw = json.dumps({"object": "list", "data": self.entries if self.entries is not None else [{"id": self.model_id}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args) -> None:
        pass


class MemoryTests(unittest.TestCase):
    def big_model(self, model_id: str | None = None, entries: list | None = None) -> int:
        handler = type("H", (_ModelHandler,), {"model_id": model_id, "entries": entries} if model_id or entries is not None else {})
        fake = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        self.addCleanup(fake.shutdown)
        self.addCleanup(fake.server_close)
        return fake.server_address[1]

    def test_a_running_big_model_blocks_the_job_and_says_which_one_to_close(self) -> None:
        port = self.big_model()
        with mock.patch.object(server, "BIG_PORTS", [port]):
            state = api("/api/status")[1]["memory"]
            self.assertEqual((state["big_model_up"], state["blocked"], state["guard"]), (True, True, "refuse"))
            self.assertEqual(state["models"], [{"port": port, "name": "Example-LLM-27B-4bit"}])
            code, resp = submit(steps=1)
        self.assertEqual(code, 409)
        self.assertIn("close it first", resp["error"])
        self.assertIn("Example-LLM-27B-4bit", resp["hint"])
        self.assertIn("Close it", resp["hint"])
        self.assertNotIn(resp["error"], [j["error"] for j in api("/api/jobs")[1]["jobs"]], "a refused request creates no job")

    def test_it_works_again_as_soon_as_the_model_is_closed(self) -> None:
        port = self.big_model()
        with mock.patch.object(server, "BIG_PORTS", [port]):
            self.assertEqual(submit(steps=1)[0], 409)
        with mock.patch.object(server, "BIG_PORTS", [1]):
            code, resp = submit(steps=1)
            self.assertEqual(code, 200)
            self.assertEqual(wait_done(resp["job"]["id"])["status"], "done")

    def test_guard_warn_runs_anyway_with_the_warning_attached(self) -> None:
        port = self.big_model()
        with mock.patch.object(server, "BIG_PORTS", [port]), mock.patch.dict(server.DEFAULTS, {"memory_guard": "warn"}):
            self.assertFalse(api("/api/status")[1]["memory"]["blocked"])
            code, resp = submit(steps=1)
        self.assertEqual(code, 200)
        self.assertIn("27B", resp["warnings"][0])
        self.assertEqual(wait_done(resp["job"]["id"])["status"], "done")

    def test_both_ports_are_checked_and_each_model_is_named(self) -> None:
        a = self.big_model("example-llm-35b-4bit")
        b = self.big_model()
        with mock.patch.object(server, "BIG_PORTS", [a, b, 1]):
            names = [m["name"] for m in server.big_models_up()]
        self.assertEqual(names, ["example-llm-35b-4bit", "Example-LLM-27B-4bit"])

    def test_a_queued_job_looks_again_before_it_starts(self) -> None:
        port = self.big_model()
        with mock.patch.dict(os.environ, {"FAKE_STEP_SLEEP": "0.3"}):
            _, first = submit(steps=5)
            code, second = submit(steps=1)
            self.assertEqual(code, 200)
            with mock.patch.object(server, "BIG_PORTS", [port]):   # the user started the big model while the second job waited
                self.assertEqual(wait_done(first["job"]["id"])["status"], "done")
                job = wait_done(second["job"]["id"])
        self.assertEqual(job["status"], "error")
        self.assertIn("Close the large local model server", job["error"])

    def test_nothing_running_means_no_block(self) -> None:
        state = api("/api/status")[1]["memory"]
        self.assertEqual((state["big_model_up"], state["blocked"], state["models"]), (False, False, []))

    def test_model_name_parsing_and_unreachable_server(self) -> None:
        self.assertEqual(server.model_name(self.big_model("/a/b/models--org--Example-LLM-35B/snapshots/abc123")), "Example-LLM-35B")
        self.assertEqual(server.model_name(self.big_model("plain-name")), "plain-name")
        self.assertEqual(server.model_name(1), "")

    def test_model_name_is_the_loaded_one_when_the_server_lists_many_cached_models(self) -> None:
        # what mlx_vlm really answers: every cached model, "loaded": true only on the one in memory (the first entry is NOT it)
        listing = [{"id": "/h/models--S--Example-LLM-27B-4bit/snapshots/c3", "loaded": False},
                   {"id": "BAAI/bge-reranker-v2-m3", "loaded": False},
                   {"id": "someorg/Example-LLM-35B-4bit", "loaded": True},
                   {"id": "mlx-community/Qwen3-1.7B-4bit", "loaded": False}]
        self.assertEqual(server.model_name(self.big_model(entries=listing)), "Example-LLM-35B-4bit")
        # nothing marked loaded (mlx_lm has no such field): the first entry, as before
        self.assertEqual(server.model_name(self.big_model(entries=[{"id": "a/Qwen3.8-27B-x"}, {"id": "b/Other-9B"}])), "Qwen3.8-27B-x")
        self.assertEqual(server.model_name(self.big_model(entries=[])), "")


class PersistenceTests(unittest.TestCase):
    def test_a_job_that_was_running_when_the_server_died_is_marked_failed_on_start(self) -> None:
        folder = server.OUT / "v-20200101-000000-dead"
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({"id": "v-20200101-000000-dead", "status": "running", "params": {"prompt": "x"}, "created": 1.0}))
        server.load_saved_jobs()
        job = api("/api/jobs/v-20200101-000000-dead")[1]["job"]
        self.assertEqual(job["status"], "error")
        self.assertIn("server stopped", job["error"])


class PresetTests(unittest.TestCase):
    def test_presets_match_mmh3turbo_list_res_when_the_venv_exists(self) -> None:
        py = ROOT / "mmh3turbo_env" / ".venv" / "bin" / "python"
        if not py.is_file():
            self.skipTest("mmh3turbo venv not present")
        out = subprocess.run([str(py), "-m", "mmh3turbo.generate", "--list-res"], capture_output=True, text=True, timeout=120,
                             env={**os.environ, "HF_HUB_OFFLINE": "1"}).stdout
        real = {}
        for line in out.splitlines():
            name, dims = line.split()
            w, h = dims.split("x")
            real[name] = (int(h), int(w))
        self.assertEqual(real, server.PRESETS)


class CliTests(unittest.TestCase):
    def cli(self, *args, port: str | None = None, check: bool = True):
        env = {**os.environ, "VIDEOSTUDIO_PORT": port or BASE.rsplit(":", 1)[1]}
        proc = subprocess.run([sys.executable, str(ROOT / "videostudio.py"), *args], capture_output=True, text=True, timeout=120, env=env)
        if check:
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.returncode, json.loads(proc.stdout)

    def test_gen_wait_and_out_copy(self) -> None:
        _, started = self.cli("gen", "a fox in snow", "--steps", "2", "--no-wait")
        self.assertIn(started["status"], ("queued", "running"))
        out = T / "copied.mp4"
        _, done = self.cli("wait", started["id"], "--out", str(out))
        self.assertEqual(done["status"], "done")
        self.assertTrue(Path(done["video"]).is_file() and out.is_file())
        self.assertEqual(done["footprint_peak_gib"], 1.23)

    def test_gen_returns_done_directly_when_it_finishes_inside_the_timeout(self) -> None:
        _, done = self.cli("gen", "a fox", "--steps", "1", "--timeout", "60")
        self.assertEqual(done["status"], "done")

    def test_i2v_needs_frames_and_gen_refuses_them(self) -> None:
        code, bad = self.cli("i2v", "move", check=False)
        self.assertEqual(code, 1)
        self.assertIn("--first-frame", bad["error"])
        frame = T / "f.png"
        frame.write_bytes(base64.b64decode(PNG))
        code, bad = self.cli("gen", "x", "--first-frame", str(frame), check=False)
        self.assertEqual(code, 1)
        _, ok = self.cli("i2v", "she smiles", "--first-frame", str(frame), "--steps", "1")
        self.assertEqual((ok["status"], ok["mode"]), ("done", "i2v"))

    def test_errors_are_json_with_a_hint(self) -> None:
        code, bad = self.cli("gen", "x", "--width", "1280", "--height", "720", check=False)
        self.assertEqual(code, 1)
        self.assertEqual(bad["status"], "error")
        self.assertIn("multiples of 32", bad["hint"])
        code, bad = self.cli("job", "v-unknown", check=False)
        self.assertEqual(code, 1)
        self.assertIn("jobs", bad["hint"])

    def test_status_jobs_gallery_presets(self) -> None:
        _, status = self.cli("status")
        self.assertTrue(status["ready"])
        self.assertEqual(set(status["defaults"]), {"res", "seconds", "steps"})
        self.assertIn("jobs", self.cli("jobs")[1])
        self.assertIn("items", self.cli("gallery", "--limit", "3")[1])
        self.assertIn("352p", self.cli("presets")[1]["presets"])

    def test_cancel_and_stop_on_a_separate_server(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = str(probe.getsockname()[1])
        env = {**os.environ, "VIDEOSTUDIO_PORT": port, "VIDEOSTUDIO_OUT": str(T / "out2"), "FAKE_STEP_SLEEP": "0.5"}
        proc = subprocess.Popen([sys.executable, str(ROOT / "server.py")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(proc.kill)
        for _ in range(50):
            with socket.socket() as s:
                s.settimeout(0.2)
                if s.connect_ex(("127.0.0.1", int(port))) == 0:
                    break
            time.sleep(0.1)
        _, started = self.cli("gen", "slow one", "--steps", "40", "--no-wait", port=port)
        time.sleep(1.5)
        _, cancelled = self.cli("cancel", started["id"], port=port)
        self.assertIn(cancelled["status"], ("running", "cancelled"))
        for _ in range(60):
            if self.cli("job", started["id"], port=port)[1]["status"] == "cancelled":
                break
            time.sleep(0.3)
        else:
            self.fail("the job never reached cancelled")
        _, stopped = self.cli("stop", port=port)
        self.assertEqual(stopped["status"], "stopped")
        _, again = self.cli("stop", port=port)
        self.assertEqual(again["status"], "stopped", "stopping a program that is not running is not an error")


class PageTests(unittest.TestCase):
    def test_page_carries_the_license_badge_and_the_controls(self) -> None:
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("MiniMax H3", html)
        for ident in ('id="prompt"', 'id="res"', 'id="seconds"', 'id="steps"', 'id="seed"', 'id="first"', 'id="last"', 'id="go"', 'id="cancel"', 'id="video"', 'id="gallery"'):
            self.assertIn(ident, html)
        self.assertIn("EU, UK", html)
        for name in ("studio.css", "haloendeavor-logo.svg", "en_point.webp", "en_work.webp"):
            self.assertIn("/static/" + name, html)
            self.assertTrue((ROOT / "static" / name).is_file(), name)
        status, body = api("/")
        self.assertEqual(status, 200)


class StartupTests(unittest.TestCase):
    def test_the_server_binds_without_a_host_name_lookup(self) -> None:
        # socket.getfqdn() (called by HTTPServer.server_bind) stalled 35 s on a Mac with a slow resolver: the studio must not ask
        with mock.patch("socket.getfqdn", side_effect=AssertionError("host-name lookup")):
            srv = server.LocalServer(("127.0.0.1", 0), server.Handler)
            try:
                self.assertEqual(srv.server_name, "127.0.0.1")
                self.assertGreater(srv.server_port, 0)
            finally:
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=1)
