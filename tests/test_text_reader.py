"""The prompt reader made on this Mac: built from a pinned download, which goes only after a good check."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
import model_list  # noqa: E402
import model_manager  # noqa: E402
import text_reader  # noqa: E402


class Lists(unittest.TestCase):
    def test_the_lists_and_the_program_mean_the_same_files(self) -> None:
        part = model_list.PARTS["h3-reader"]
        (source,) = model_manager.source_rows(part)
        self.assertEqual(source["dest"], text_reader.SOURCE)
        self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual({Path(p) for p in part["check"]}, set(text_reader.SIZES))
        self.assertAlmostEqual(part["size_gb"], sum(text_reader.SIZES.values()) / 1e9, delta=0.1)


class Program(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.reader, self.words, self.source = d / "r", d / "w", d / "s"
        for name, value in (("READER", self.reader), ("WORDS", self.words), ("SOURCE", self.source), ("SIZES", {self.reader: 3, self.words: 2})):
            patch = mock.patch.object(text_reader, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def build(self, wrong: str = "", size: int = 3, keep: bool = False) -> int:
        gguf = types.SimpleNamespace(GGUFFile=lambda path: path)
        with mock.patch.dict(sys.modules, {"mmh3turbo": types.ModuleType("mmh3turbo"), "mmh3turbo.gguf": gguf}), \
             mock.patch.object(text_reader, "write_reader", lambda _g, out: out.write_bytes(b"x" * size)), \
             mock.patch.object(text_reader, "write_words", lambda _g, out: out.write_bytes(b"xx")), \
             mock.patch.object(text_reader, "verify", lambda *_a: wrong):
            return text_reader.build(keep)

    def test_the_download_goes_only_after_a_good_check(self) -> None:
        self.assertEqual(self.build(), 1)                       # nothing to build from
        self.source.write_bytes(b"gguf")
        for bad in ({"wrong": "a layer differs"}, {"size": 4}):
            self.assertEqual(self.build(**bad), 1)
            self.assertTrue(self.source.is_file())
            self.assertEqual(sorted(p.name for p in self.source.parent.iterdir()), ["s"])
        self.assertEqual(self.build(keep=True), 0)
        self.assertTrue(text_reader.complete() and self.source.is_file())
        self.assertEqual(self.build(), 0)
        self.assertTrue(text_reader.complete() and not self.source.exists())
        self.assertEqual(self.build(), 0)                       # again: nothing to do

    def test_the_package_is_pointed_at_this_reader_with_a_cache_of_its_own(self) -> None:
        seen = []
        text = types.SimpleNamespace(BUNDLE="old", cached_encode=lambda g, p, c: seen.append((g, p, c)))
        weights = types.SimpleNamespace(TEXT_BUNDLE="old", CACHE="/c", text_gguf=lambda: "old")
        package = types.ModuleType("mmh3turbo")
        package.text_encoder, package.weights = text, weights
        with mock.patch.dict(sys.modules, {"mmh3turbo": package, "mmh3turbo.text_encoder": text, "mmh3turbo.weights": weights}):
            text_reader.install()
        text.cached_encode(weights.text_gguf(), "a cat")
        self.assertEqual((text.BUNDLE, weights.TEXT_BUNDLE), (str(self.reader),) * 2)
        self.assertEqual(seen, [(str(self.words), "a cat", "/c/text-q4")])


if __name__ == "__main__":
    unittest.main()
