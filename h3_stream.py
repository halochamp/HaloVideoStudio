"""MiniMax-H3 with little RAM: the weights are read from the SSD block by block instead of standing in memory.

Used by vs_runner.py (mmh3turbo 0.1.0).  The arithmetic is the package's own; only WHERE the weights stand changes, so the clip
stays the same byte for byte.  Four stages held everything at once:
  text encoder   15.2 GB  -> one of its 50 layers at a time
  DiT            19.3 GB  -> `AHEAD` blocks of 387 MB read ahead by one thread while the GPU works on the current one
  token refiner   1.6 GB  -> dropped after the prompt has been embedded (it runs once)
  VAE decoder     9.7 GB  -> kept in the file's 16 bits, each weight widened to 32 only while it is used
"""
from __future__ import annotations

import json
import os
import queue
import threading

import mlx.core as mx
import numpy as np

AHEAD = 2


class BlockReader:
    """Hands out the raw bytes of block 0..n-1 again and again; one thread stays `AHEAD` blocks in front."""

    def __init__(self, path, spans):
        self._fd = os.open(path, os.O_RDONLY)
        if os.environ.get("H3_STREAM_NOCACHE") == "1":      # measuring only: every byte really comes from the SSD
            import fcntl
            fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
        size = max(length for _, length in spans)
        self._free: queue.Queue = queue.Queue()
        self._full: queue.Queue = queue.Queue()
        for _ in range(AHEAD):
            self._free.put(np.empty(size, np.uint8))
        self._spans = spans

    def start(self, passes):
        """Exactly as many rounds as the clip has steps: the thread and its buffers are gone when the last one is read."""
        threading.Thread(target=self._read, args=(passes,), daemon=True).start()

    def _read(self, passes):
        try:
            for _ in range(passes):
                for i, (off, length) in enumerate(self._spans):
                    buf = self._free.get()
                    view, done = memoryview(buf)[:length], 0
                    while done < length:
                        n = os.preadv(self._fd, [view[done:]], off + done)
                        if n <= 0:
                            raise OSError(f"block {i}: the weight file ends early")
                        done += n
                    self._full.put((i, buf))
        except BaseException as exc:  # noqa: BLE001 - told to the main thread, which would wait for ever otherwise
            self._full.put((-1, exc))

    def take(self, i):
        got, buf = self._full.get()
        if got < 0:
            raise buf
        if got != i:
            raise RuntimeError(f"block {got} came where {i} was expected")
        return buf

    def give_back(self, buf):
        self._free.put(buf)


def install() -> None:
    import mmh3turbo.denoise as denoise
    import mmh3turbo.model as model
    import mmh3turbo.text_encoder as text
    import mmh3turbo.vae as vae

    def load(cls, path, c=model.CFG):
        idx = json.load(open(path + ".idx"))
        meta = idx.pop("__meta__", {})
        blob = np.memmap(path + ".bin", dtype=np.uint8, mode="r")

        def get(name):
            r = idx[name]
            return mx.array(np.frombuffer(blob[r["off"]:r["off"] + r["len"]].tobytes(), dtype=np.dtype(r["dt"])).reshape(r["shape"]))

        aux, spans, parts = {"__meta__": meta}, [], []
        for i in range(c.n_blocks):
            aux[f"L{i}.adaw"], aux[f"L{i}.adab"] = get(f"L{i}.adaw"), get(f"L{i}.adab")
            rows = {k[len(f"L{i}."):]: r for k, r in idx.items() if k.startswith(f"L{i}.") and ".ada" not in k}
            low = min(r["off"] for r in rows.values())
            spans.append((low, max(r["off"] + r["len"] for r in rows.values()) - low))
            parts.append([(tag.replace(".", "_"), r["off"] - low, r["len"], np.dtype(r["dt"]), r["shape"]) for tag, r in rows.items()])
        for k in idx:
            if not k.startswith("L") or "." not in k:
                aux[k] = get(k)
        mx.eval([v for v in aux.values() if isinstance(v, mx.array)])
        self = cls([], c, aux)
        self._reader = BlockReader(path + ".bin", spans)
        self._parts = parts
        self._ones = {"dout": mx.ones((c.attn_dim,), mx.float32), "dw2": mx.ones((c.mlp_hidden,), mx.float32)}
        mx.eval(list(self._ones.values()))     # made once: Block() evaluates them, and that would wait for the GPU at every block
        return self

    def step(self, x, cos, sin, mods, mrow):
        before = None
        for i, parts in enumerate(self._parts):
            buf = self._reader.take(i)
            w = dict(self._ones)
            for tag, off, length, dt, shape in parts:
                w[tag] = mx.array(buf[off:off + length].view(dt).reshape(shape))      # a copy: the buffer is free again
            self._reader.give_back(buf)
            x = model.Block(w, self.c)(x, cos, sin, mods[i], mrow)
            del w
            mx.async_eval(x)
            if before is not None:
                mx.eval(before)               # at most two blocks are in the GPU's hands
            before = x
        mx.eval(x)
        return x

    embed_text = model.Model.embed_text

    def embed_once(self, states):
        out = embed_text(self, states)
        mx.eval(out)
        for k in [k for k in self.aux if k.startswith(("token_refiner.", "condition_proj."))]:
            del self.aux[k]
        mx.clear_cache()
        return out

    run = denoise.Denoiser.run

    def run_streamed(self, text_emb, steps=20, seed=0, progress=True):
        self.m._reader.start(steps)
        return run(self, text_emb, steps, seed, progress)

    denoise.Denoiser.run = run_streamed
    model.Model.load = classmethod(load)
    model.Model.step = step
    model.Model.embed_text = embed_once
    text.FastTextEncoder = layered(text)

    class HalfWeights(dict):
        def __getitem__(self, key):
            return dict.__getitem__(self, key).astype(mx.float32)

    def load_decoder(cls, path):
        st = vae.Safetensors(path)
        keep = ("decoder.", "latents_mean", "latents_std", "post_quant_conv")
        w = HalfWeights()
        for k in st.keys():
            if k.startswith(keep):
                w[k] = mx.array(st.get(k, np.float16 if st.header[k]["dtype"] == "F16" else np.float32))
        mx.eval(list(w.values()))
        return cls(w)

    vae.Decoder.load = classmethod(load_decoder)


def layered(text):
    class LayeredTextEncoder(text.FastTextEncoder):
        """The package's own encode(); `self.w` forgets a layer when the next one is asked for."""

        class _Weights(dict):
            layer = "0"

            def __getitem__(self, key):
                layer = key.split(".", 1)[0]
                if layer != self.layer:
                    for old in [k for k in self if k.split(".", 1)[0] == self.layer]:
                        del self[old]
                    self.layer = layer
                return dict.__getitem__(self, key)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.w = self._Weights(self.w)

    return LayeredTextEncoder
