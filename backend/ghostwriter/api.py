"""Component 2 - Ghost Writer API (FastAPI), which also serves component 1.

GET  /       the review screen (React, no build step: backend/ghostwriter/web/)

POST /read   multipart image  -> PageResult (words, scores, alternatives)
POST /fix    one line + pins  -> LineResult (re-decoded around the user's fix)
POST /demo   no upload        -> PageResult for the bundled demo page
GET  /demo/page.png           -> the demo page image
GET  /health
"""
from __future__ import annotations

import json
import mimetypes
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import intake
from .config import REPO_ROOT, Settings
from .models import FixRequest, LineResult, PageResult
from .pipeline import GhostWriter
from .reader import StaticReader

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
DEMO_DIR = REPO_ROOT / "data" / "demo"
WEB_DIR = Path(__file__).parent / "web"

settings = Settings()
app = FastAPI(title="Ghost Writer API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def writer() -> GhostWriter:
    return GhostWriter.from_settings(settings)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "reader": settings.reader, "checker": settings.checker}


@app.post("/read", response_model=PageResult)
async def read(file: UploadFile = File(...)) -> PageResult:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB.")
    try:
        gray = intake.load_gray(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return writer().read_page(gray)


@app.post("/fix", response_model=LineResult)
def fix(req: FixRequest) -> LineResult:
    return writer().fix(req)


@app.get("/demo/page.png")
def demo_image() -> FileResponse:
    return FileResponse(DEMO_DIR / "page.png", media_type="image/png")


@app.post("/demo", response_model=PageResult)
def demo() -> PageResult:
    """Reads data/demo/page.png with the hand-keyed reader guesses in
    data/demo/reader_guesses.json, so the whole flow can be shown before the
    fine-tuned reader exists. The response says so in ``notes``."""
    guesses = json.loads((DEMO_DIR / "reader_guesses.json").read_text(encoding="utf-8"))
    w = writer()
    demo_writer = GhostWriter(StaticReader(guesses["words"]), w.lookup, w.decoder, w.checker)
    gray = intake.load_gray((DEMO_DIR / "page.png").read_bytes())
    result = demo_writer.read_page(gray)
    result.notes.insert(0, "Demo page: reader guesses are hand-keyed, not from the trained reader.")
    return result


# Component 1, the review screen: React (no build step) served by this same app.
# Mounted last, so the API routes above always win.
mimetypes.add_type("text/javascript", ".js")  # Windows may map .js to text/plain
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="review-screen")
