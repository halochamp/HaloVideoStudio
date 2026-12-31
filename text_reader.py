#!/usr/bin/env python3
"""MiniMax-H3's prompt reader (Qwen3-VL 32B, 50 layers), made on this Mac from the Q4_K_M GGUF.

Run with the video environment's python:   python text_reader.py build [--keep-source] | check
    build   the download (weights/source_h3.txt) -> two files in FOLDER; the download is deleted when they passed the check
    check   are the two files complete? exit 0 / 1

  reader_4bit.safetensors   the 50 layers in MLX's 4 bits, written layer by layer (about 1 GiB of memory, not 15)
  words.gguf                the word table alone, bytes unchanged: the one part of the GGUF a finished reader still needs

Why: docs/NOTES.md, "The prompt reader".  The Models window runs it; nobody has to call it by hand.  Needs mmh3turbo only for the GGUF's format and its layer names.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys

FOLDER = Path.home() / ".cache/mmh3turbo/h3-text-encoder-q4"
READER, WORDS = FOLDER / "reader_4bit.safetensors", FOLDER / "words.gguf"
SOURCE = FOLDER / "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"      # = the place in weights/source_h3.txt
HEADER = 160 * 1024      # room kept for the list of parts at the head of the reader (it needs about 118 KiB)
SIZES = {READER: 8 + HEADER + 15239219200, WORDS: 437575776}      # exact: the same source always gives the same files
TABLE = "model.embed_tokens.weight"
MAX_ERROR = 0.15      # how far a 4-bit layer may be from the GGUF's own 4 bits (relative; measured 0.09)


def complete() -> bool:
    return all(p.is_file() and p.stat().st_size == size for p, size in SIZES.items())


def _say(text: str) -> None:
    print(f"[text_reader] {text}", flush=True)


def write_words(gguf, out: Path) -> None:
    """A GGUF (version 3, no metadata) that holds the word table alone."""
    table = gguf.tensors[TABLE]
    name = TABLE.encode()
    head = struct.pack("<IIQQ", 0x46554747, 3, 1, 0) + struct.pack("<Q", len(name)) + name + struct.pack("<I", len(table.shape))
    head += b"".join(struct.pack("<Q", d) for d in reversed(table.shape)) + struct.pack("<IQ", table.ggml_type, 0)
    with open(out, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        gguf.raw(TABLE).tofile(f)


def write_reader(gguf, out: Path) -> None:
    """mmh3turbo.text_encoder.build_bundle, one layer in memory at a time."""
    import mlx.core as mx
    import numpy as np
    from mmh3turbo.text_encoder import LAYER_KEYS, N_LAYERS, NORM_KEYS, QBITS, QGROUP

    def layer(i: int):
        for key in NORM_KEYS:
            yield f"{i}.{key}", np.asarray(gguf.get(f"model.layers.{i}.{key}.weight", np.float32))
        for key in LAYER_KEYS:
            parts = mx.quantize(mx.array(gguf.get(f"model.layers.{i}.{key}.weight", np.float32)), group_size=QGROUP, bits=QBITS)
            mx.eval(*parts)
            for tag, part in zip("qsb", parts):
                yield f"{i}.{key}.{tag}", np.array(part)
            mx.clear_cache()

    kinds = {"float32": "F32", "uint32": "U32"}
    head, at = {}, 0
    with open(out, "wb") as f:      # safetensors: length of the list, the list (blanks may follow), the data
        f.write(struct.pack("<Q", HEADER) + b" " * HEADER)
        for i in range(N_LAYERS):
            for name, a in layer(i):
                head[name] = {"dtype": kinds[str(a.dtype)], "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
                f.write(memoryview(np.ascontiguousarray(a)).cast("B"))
                at += a.nbytes
            if i % 5 == 4:
                _say(f"layer {i + 1}/{N_LAYERS}")
        raw = json.dumps(head, separators=(",", ":")).encode()
        if len(raw) > HEADER:
            raise SystemExit("the list of parts does not fit in its room")
        f.seek(8)
        f.write(raw)


def verify(gguf, reader: Path, words: Path) -> str:
    """'' or what is wrong: every layer there, three matrices close to the source, the word table byte for byte."""
    import mlx.core as mx
    import numpy as np
    from mmh3turbo.gguf import GGUFFile
    from mmh3turbo.text_encoder import LAYER_KEYS, N_LAYERS, NORM_KEYS, QBITS, QGROUP
    small = GGUFFile(str(words))
    if small.tensors[TABLE].shape != gguf.tensors[TABLE].shape or not np.array_equal(small.raw(TABLE), gguf.raw(TABLE)):
        return "the word table differs from the download"
    w = mx.load(str(reader), format="safetensors")
    want = {f"{i}.{k}" for i in range(N_LAYERS) for k in NORM_KEYS} | {f"{i}.{k}.{t}" for i in range(N_LAYERS) for k in LAYER_KEYS for t in "qsb"}
    if set(w) != want:
        return f"{len(want ^ set(w))} parts are missing or unknown"
    for name in ("0.self_attn.q_proj", f"{N_LAYERS // 2}.mlp.up_proj", f"{N_LAYERS - 1}.mlp.down_proj"):
        i, key = name.split(".", 1)
        true = mx.array(gguf.get(f"model.layers.{i}.{key}.weight", np.float32))
        got = mx.dequantize(w[name + ".q"], w[name + ".s"], w[name + ".b"], group_size=QGROUP, bits=QBITS)
        error = (mx.linalg.norm(got - true) / mx.linalg.norm(true)).item()
        _say(f"{name}: {error:.1%} from the download")
        if not error < MAX_ERROR:
            return f"{name} is {error:.0%} away from the download"
    return ""


def build(keep_source: bool = False) -> int:
    if complete():
        _say("the prompt reader is ready")
    else:
        if not SOURCE.is_file():
            _say(f"the download is missing: {SOURCE}")
            return 1
        from mmh3turbo.gguf import GGUFFile
        gguf = GGUFFile(str(SOURCE))
        reader, words = READER.with_name(READER.name + ".part"), WORDS.with_name(WORDS.name + ".part")
        write_words(gguf, words)
        write_reader(gguf, reader)
        wrong = verify(gguf, reader, words)
        for part, final in ((reader, READER), (words, WORDS)):
            if not wrong and part.stat().st_size != SIZES[final]:
                wrong = f"{final.name} has {part.stat().st_size} bytes, expected {SIZES[final]}"
        if wrong:
            reader.unlink()
            words.unlink()
            _say(f"FAILED: {wrong}. Nothing was replaced; the download stays.")
            return 1
        reader.replace(READER)
        words.replace(WORDS)
        _say("built and checked")
    if not keep_source and SOURCE.is_file():
        SOURCE.unlink()
        _say("the download is no longer needed and was deleted")
    return 0


def install() -> tuple[str, str]:
    """Points mmh3turbo at this reader; its text cache is keyed by the prompt alone, so this reader gets a cache of its own."""
    import mmh3turbo.text_encoder as text
    import mmh3turbo.weights as weights
    encode, cache = text.cached_encode, os.path.join(weights.CACHE, "text-q4")
    text.BUNDLE = weights.TEXT_BUNDLE = str(READER)
    weights.text_gguf = lambda: str(WORDS)
    text.cached_encode = lambda gguf, prompt, cache_dir=cache: encode(gguf, prompt, cache_dir)
    return str(READER), str(WORDS)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        sys.exit(build("--keep-source" in sys.argv))
    if sys.argv[1:] == ["check"]:
        sys.exit(0 if complete() else 1)
    print(__doc__)
    sys.exit(2)
