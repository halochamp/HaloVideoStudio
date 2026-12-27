"""The model of HaloVideoStudio (see model_manager.py). The weights go where the mmh3turbo package looks for them."""
import os
from pathlib import Path

STUDIO = "HaloVideoStudio"
ROOT = Path(__file__).resolve().parent
ENV = ROOT / "mmh3turbo_env/.venv"
TOOLS = [{"name": "ffmpeg", "why": "ใช้ทำไฟล์วิดีโอ", "how": "brew install ffmpeg"}]


def place(where: str) -> str:
    hub = os.environ.get("HF_HUB_CACHE") or (os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None)
    return hub + where[len("~/.cache/huggingface/hub"):] if hub and where.startswith("~/.cache/huggingface/hub") else where


PARTS = {
    "env-video": {"kind": "env", "title": "ชุดโปรแกรมวิดีโอ", "path": str(ENV), "size_gb": 1.5, "needs": ["mmh3turbo", "mlx"], "run": [
        ["uv", "venv", "--allow-existing", "--python", "3.11", str(ENV)],
        ["uv", "pip", "install", "--python", str(ENV / "bin/python"), "-r", "requirements-video.lock.txt"]]},
    "minimax-h3": {"kind": "files", "title": "โมเดล MiniMax-H3", "manifest": os.environ.get("VIDEOSTUDIO_MANIFEST", "weights/manifest_h3.txt")},
}

MODELS = [
    {"id": "minimax-h3", "title": "MiniMax-H3 (Turbo)", "about": "สร้างวิดีโอพร้อมเสียงจากข้อความหรือจากภาพ", "ram_gib": 31,
     "parts": ["env-video", "minimax-h3"],
     "license": "MiniMax-H3 License: ห้ามใช้ในสหภาพยุโรป สหราชอาณาจักร เกาหลีใต้ และสหรัฐอเมริกา",
     "license_url": "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
     "warning": "เงื่อนไขของโมเดลนี้ห้ามใช้ และห้ามแสดงผลงานที่สร้าง ในสหภาพยุโรป สหราชอาณาจักร เกาหลีใต้ และสหรัฐอเมริกา การดาวน์โหลดคือการยอมรับเงื่อนไขนี้"},
]
