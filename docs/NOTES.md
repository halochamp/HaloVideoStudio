# HaloVideoStudio — technical notes (measurements from one Apple M5 / 48 GB Mac, 2026-11-15 to 2026-12-31)

## What it runs

- **MiniMax-H3** (MiniMaxAI/MiniMax-H3): 33B joint video+audio diffusion transformer (50-block DiT over one packed sequence
  `[text | keyframes | audio | video]`), Qwen3-VL-32B text tower, own video/audio VAEs. 4-15 s clips at 768p, 32 kHz stereo (model card).
- **mmh3turbo 0.1.0** (PyPI, MIT, by `vra`; the GitHub repo `vra/mmh3turbo` is gone, mirror `shadowcz007/mmh3turbo-mirror`): MLX port with
  hand-written int8 Metal kernels. Audited by reading the whole sdist (sha256 `b10ba755…19a`): only an ffmpeg `subprocess` with fixed
  arguments and `huggingface_hub` downloads; no sockets/pickle/eval. The installed `src/mmh3turbo` is byte-identical to it.
  `vs_runner.py` refuses to run any other version (the printed format is what `server.py` parses).
- Author's numbers (M5 Pro 51 GB, 12 steps, 5 s clip): 352p 3.3 min, 480p 6, 704p 21, 768p 32; peak memory 22 GiB (352p) / 31 GiB (768p).
  Measured here: see "Measured on this Mac" below (matches the author's: 352p 5 s = 3.2 min).

## Files (39.6 GiB)

| what | repo | size | where |
|---|---|---|---|
| int8 DiT bundle `dit.bin` + `dit.idx` | yunfengwang/mmh3turbo-bundles | 19.5 GiB | `~/.cache/mmh3turbo/` |
| prompt reader `reader_4bit.safetensors` + `words.gguf`, made here by `text_reader.py` from realrebelai/MiniMax-H3_GGUFs Q4_K_M (14.58 GB, deleted afterwards) | - | 14.2 + 0.4 GiB | `~/.cache/mmh3turbo/h3-text-encoder-q4/` |
| video VAE fp16, audio VAE fp32 | Comfy-Org/MiniMax-H3 | 4.85 + 0.56 GiB | `…/models--Comfy-Org--MiniMax-H3/blobs/<sha256>` |
| tokenizer.json | MiniMaxAI/MiniMax-H3 | 7 MB | `…/models--MiniMaxAI--MiniMax-H3/snapshots/main/FL2VA/tokenizer/` |

## Gotchas found

- **Stock `uvx mmh3turbo` would fail:** it downloads the GGUF as `MiniMax-H3-Qwen3VL-32B-TextEncoder-Q2_K.gguf`, renamed upstream. The package
  looks files up by **size** in the blob folders, so `model_manager.py` places them itself. `preflight()` calls `text_gguf()` even with the
  bundles present; `text_reader.install()` points it at the word table alone.
- **A `.part` file in a blob folder looks like the real file** to that size matching (video VAE 4-6 GB, GGUF > 5 GB). `server.model_state()` therefore
  trusts only the exact sizes in the manifest, never the package's finder.
- `generate.main` passes `progress=False` to `Denoiser.run`; `vs_runner.py` wraps it to `True` so `step i/N sigma s Xs` lines exist (ETA).
- `uv pip install` opens ~48 connections and starves a download on a slow link (~0.4 MB/s here): use `UV_CONCURRENT_DOWNLOADS=1`.
  3 parallel download connections measured slower (390 KB/s) than 1 (537 KB/s).
- Canvas sides must be multiples of 32 (1280x720 is invalid; `720p` = 1280x704). Text encodings are cached in `~/.cache/mmh3turbo/text-q4`.
- Output of one run: `video.mp4`, `audio.wav`, `preview.gif`, `strip.png`, `frame_*.png`. No ffmpeg → frames + wav only.

## Decisions

- Server is stdlib-only and imports no MLX; one subprocess per job so memory returns at exit; cancel kills the process group.
- Optional memory guard: if `VIDEOSTUDIO_BIG_PORTS` names ports of other large local model servers and one is open, the server **refuses the job and says which port to close** (`defaults.json` `memory_guard: "warn"` would only warn). Disabled by default.
- Duration/steps limits in `server.py` are sanity bounds only until the smoke test measures this Mac.

## Low-RAM mode: the weights are read from the SSD (2026-12-31)

Stock, everything stands in memory at once: 50 DiT blocks of 387 MB, a token refiner that is needed once, the 15 GB prompt reader, and a VAE decoder widened to 32 bits.
`h3_stream.py` reads the prompt reader layer by layer and the DiT block by block (one thread stays two blocks ahead of the GPU), drops the refiner after its one use and keeps the
decoder in its 16 bits. The arithmetic is the package's own, so frames and sound are **byte-identical**.

| clip | before | streamed | time |
|---|---|---|---|
| 256p, 2 s, 4 steps | 21.83 GiB | 6.80 GiB | 2.41 s per step (2.52 before) |
| 352p, 5 s, 12 steps | 23.13 GiB | **6.5 GiB** | 3.5 min (3.3 before) |
| 352p, 15 s | 27.98 GiB | 9.72 GiB | 57.6 s per step |
| 768p, 5 s | 31 GiB (author) | 14.53 GiB | 143 s per step |

- For small clips the decoder is the peak; above that the denoising is, and it grows with picture size x length.
- With free RAM most blocks come from macOS's file cache, and macOS takes that memory back when a program needs it. **Not measured: a Mac under memory pressure**, where every
  block really comes from the SSD.

## The prompt reader (2026-12-31)

- Before: the ready-made `qwen3vl_4bit.safetensors`, which had been built from a **2-bit** GGUF. Now `text_reader.py` builds it on your Mac from the Q4_K_M file: every layer is unpacked
  and rounded to MLX's 4 bits (groups of 64), one layer in memory at a time: about 40 s, 3.5-5.1 GiB. Three matrices are compared with the download (9 % apart, the rounding) before the
  download is deleted; a failed check keeps it and replaces nothing.
- Of the GGUF a finished reader needs only the word table (0.44 GB, copied unchanged): identical output for 10 of 10 prompts.
- Four pairs of speaking clips compared blind, 2-bit against 4-bit source: 2 : 2 for the mouth, no difference in the voice. The 4-bit one is nearer to the original (the same sentence in Thai
  and in English: similarity 0.42 against 0.34) and costs neither memory nor time.

## Speech (2026-12-31)

- H3 speaks what stands in `<d>[Language] ...</d>` after a speaker mark: `The man (S1) says: <d>[Thai] สวัสดีครับ</d>`. The model card promises 11 languages; Thai is not among them, yet every
  word was right in all the Thai clips made here (12 of them, 5 s, one speaker, checked with speech recognition). Not tried: long sentences, two speakers, numbers, singing.
- The maker's prompt form has three fields: `integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`.
- `<d>` and six more tokens stand only in the model's `tokenizer_config.json`, which the package does not read; `vs_runner.add_h3_tokens` adds them.

## Measured before the weights were streamed (2026-11-15; M5, 48 GB, other big models closed, 12 steps, real weights)

| clip | total | denoise | decode | `footprint_peak_gib` |
|---|---|---|---|---|
| 256p, 2 s | 0.8 min | 0.5 min | - | 21.80 |
| 352p, 2 s | 1.4-1.5 min (4.4 s/step, decode 16.5 s) | 0.9 min | 16.5 s | 21.94-22.02 |
| 352p, 5 s | 3.2 min | 2.3 min | - | 23.16 |
| 352p, **15 s** (362 frames, seq 23,577) | **13.4 min** | 11.2 min (55.7 s/step) | 108.8 s | **27.98** |

- **Buffer cache** (still part of low-RAM mode): `vs_runner.py` caps it (`VIDEOSTUDIO_LOW_RAM_CACHE_MIB`, server default 128,
  `defaults.json` `"low_ram": false` turns it off). 352p/2 s/seed 1: no cap **25.54 GiB**, 512 MiB 22.32, 128 MiB **21.94**; s/step identical (4.41-4.44),
  frames and audio **byte-identical** (md5) in all three. Saves 3.6 GiB (14 %).
- **A scene written in Thai does NOT work** (Thai speech does, see above): "ลูกบอลสีแดงกลิ้งไปบนพื้นไม้" gave a couple on a sofa, "แมวสีส้มนั่งอยู่บนขอบหน้าต่าง" a sleeping man; the model does tokenize
  Thai (18 tokens vs 8 for the English twin, different embedding) but does not follow it. The English twin was exact (red ball on a wooden floor, shadows, camera
  follows). The server refuses prompts that are >=30 % Thai letters (400 + hint) and warns on a few Thai words. Translate to English before calling the CLI.
- Same prompt + seed reproduces the same clip (frames identical across the three cap settings). Quality at 352p is good for a 608x352 clip, with audio.
- **i2v works** (`--first-frame`, frame 0 taken from an earlier clip): frame 0 matches the image, the ball then rolls right as asked; 352p/2 s = 1.6 min, 22.19 GiB, 4.62 s/step.
- **15 s clip (the model's maximum) works at 352p**: 15.07 s long with stereo audio, same red ball in every part of the clip, camera glides along the floor; time grows
  faster than the length (5 s -> 15 s = x4.2: attention is quadratic in the sequence) and RAM rose to ~28 GiB.
- **People talking (352p/5 s, 3.4 min, 23.1 GiB each)**: three prompts with two people at a cafe table (plain conversation, English dialogue in quotes, a few non-English phrases in quotes): two people facing each other, mouths open in several frames, stable faces and clothes across the clip. Audio is stereo 32 kHz and loud (RMS -12.5 to -14 dBFS, peak 1.0). **What was said could not be checked** (no speech-to-text was installed): a listener must judge whether it is real speech and whether it matches the lips.
- Not measured: 480p and above with long clips, `--last-frame`, the page's own buttons in a real browser session (the page renders in headless Chrome and its status API is live).
- `videostudio.py wait` prints progress on **stderr** and the JSON on stdout: do not merge them with `2>&1` when parsing.
