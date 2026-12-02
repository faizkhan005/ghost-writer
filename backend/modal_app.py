"""The Ghost Writer app on Modal: FastAPI API + the React review screen + the reader,
in one CPU container that sleeps when idle. Components 3-7 and 9 run inside it.
The Qwen checker (component 8) is a separate GPU app in the same Modal workspace
(checker_service/app.py), called only for doubtful words, so opening the page never
wakes the GPU. Inside one workspace no extra keys are needed to reach it.

Deploy:  modal deploy backend/modal_app.py   (GitHub: Actions -> deploy-app-modal)
Options, read at deploy time (GitHub repository variables in the workflow):
  GW_READER_MODEL  reader on the Hugging Face Hub (default: the base gregg-vision)
  GW_CHECKER       "modal" (default) or "off"
"""
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
READER_MODEL = os.environ.get("GW_READER_MODEL") or "grascii/gregg-vision-v0.2.1"
CHECKER = os.environ.get("GW_CHECKER") or "modal"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    # CPU-only PyTorch: no CUDA libraries, a much smaller image
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("fastapi>=0.115", "uvicorn>=0.30", "python-multipart", "pydantic>=2.7",
                 "numpy", "opencv-python-headless", "grascii>=0.11", "modal>=1.0",
                 "transformers>=4.51", "pillow")
    .env({
        "GW_READER": "gregg-vision",
        "GW_READER_MODEL": READER_MODEL,
        "GW_CHECKER": CHECKER,
        "GW_CHECKER_APP": "ghost-writer-checker",
        "GW_LM_PATH": "/app/data/lm/seed_corpus.txt",
    })
    .add_local_dir(ROOT / "backend" / "ghostwriter", "/app/backend/ghostwriter",
                   ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "data" / "lm", "/app/data/lm")
    .add_local_dir(ROOT / "data" / "demo", "/app/data/demo")
)
hf_cache = modal.Volume.from_name("ghost-writer-hf-cache", create_if_missing=True)
app = modal.App("ghost-writer-api", image=image)


@app.function(cpu=2.0, memory=4096, scaledown_window=300, timeout=600,
              volumes={"/root/.cache/huggingface": hf_cache})
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/app/backend")
    from ghostwriter.api import app as fastapi_app

    return fastapi_app
