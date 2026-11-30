"""Components 1 + 2 deployment: the Ghost Writer API, which also serves the
React review screen, on one Modal CPU container that sleeps when idle.
Components 3-7 and 9 run inside it; the checker (8) is a separate GPU app
called only for doubtful words. The web/ folder ships inside the package dir.

Deploy:  modal deploy backend/modal_app.py   (prints the app URL: open it)
Config:  a Modal secret "ghost-writer-api" with GW_* variables, e.g.
         GW_READER_MODEL=<your-hf-user>/gregg-vision-ghostwriter-onnx
         GW_CHECKER=modal
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("fastapi>=0.115", "python-multipart", "pydantic>=2.7", "numpy",
                 "opencv-python-headless", "grascii>=0.11", "modal>=1.0",
                 "torch", "transformers>=4.47", "optimum[onnxruntime]>=1.21", "pillow")
    .add_local_dir(ROOT / "backend" / "ghostwriter", "/app/backend/ghostwriter")
    .add_local_dir(ROOT / "data" / "lm", "/app/data/lm")
    .add_local_dir(ROOT / "data" / "demo", "/app/data/demo")
)
hf_cache = modal.Volume.from_name("ghost-writer-hf-cache", create_if_missing=True)
app = modal.App("ghost-writer-api", image=image)


@app.function(cpu=2.0, memory=4096, scaledown_window=300, timeout=300,
              volumes={"/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("ghost-writer-api")])
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/app/backend")
    from ghostwriter.api import app as fastapi_app

    return fastapi_app
