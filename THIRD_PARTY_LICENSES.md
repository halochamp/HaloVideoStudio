# Third-party software and model licences

HaloVideoStudio's own code is MIT (see `LICENSE`). It contains **no model weights**; it downloads them from Hugging Face when you press Download (or run `models download`).
**You are responsible for following each licence below.**

| Component | Used for | Licence |
|---|---|---|
| **MiniMax-H3** weights (`MiniMaxAI/MiniMax-H3`, `Comfy-Org/MiniMax-H3`, `yunfengwang/mmh3turbo-bundles`, the prompt reader from `realrebelai/MiniMax-H3_GGUFs`, converted to 4 bits on your Mac) | video + audio generation | **MiniMax H3 Community License Agreement** - worldwide **except the EU, the UK, South Korea and the USA**; use or display of the model or its outputs outside the Applicable Territory is not authorized; extra commercial terms apply. Read https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE before installing the weights |
| `mmh3turbo` 0.1.0 (PyPI) | MLX port of H3 with int8 Metal kernels | MIT |
| MLX, huggingface_hub, tokenizers, Pillow, NumPy and their dependencies | runtime | MIT / Apache-2.0 / BSD / HPND (see each project) |
| ffmpeg (optional, from your system) | mp4 muxing, preview | LGPL/GPL depending on your build |

## Responsible use

Do not use this software to create deceptive, sexual or non-consensual imagery of real people, or to sexualise minors. Label AI-generated clips as such.
Follow the MiniMax Acceptable Use Policy (Exhibit A of the licence).
