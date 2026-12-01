"""Runtime settings, read from environment variables (prefix GW_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"GW_{name}", default)


@dataclass
class Settings:
    # Component 4: "gregg-vision" (HF / local checkpoint) or "static" (demo + tests)
    reader: str = field(default_factory=lambda: _env("READER", "gregg-vision"))
    # One HF model id, or several separated by commas for an ensemble.
    reader_model: str = field(default_factory=lambda: _env("READER_MODEL", "grascii/gregg-vision-v0.2.1"))
    # 10 spellings per outline: on unseen phrases, right word in list 0.763 (top-5) -> 0.813.
    reader_top_k: int = field(default_factory=lambda: int(_env("READER_TOP_K", "10")))

    # Component 5
    dictionaries: list[str] = field(
        default_factory=lambda: _env("DICTIONARIES", ":preanniversary :preanniversary-phrases").split()
    )
    uncertainty: int = field(default_factory=lambda: int(_env("UNCERTAINTY", "1")))
    max_candidates: int = field(default_factory=lambda: int(_env("MAX_CANDIDATES", "20")))

    # Component 6: a KenLM .arpa/.bin file, or a plain-text corpus for the built-in backoff LM
    lm_path: str = field(
        default_factory=lambda: _env("LM_PATH", str(REPO_ROOT / "data" / "lm" / "seed_corpus.txt"))
    )
    beam_size: int = field(default_factory=lambda: int(_env("BEAM", "8")))
    w_reader: float = field(default_factory=lambda: float(_env("W_READER", "1.0")))
    w_lm: float = field(default_factory=lambda: float(_env("W_LM", "1.0")))
    w_checker: float = field(default_factory=lambda: float(_env("W_CHECKER", "2.0")))

    # Component 7
    doubt_threshold: float = field(default_factory=lambda: float(_env("DOUBT_THRESHOLD", "1.0")))

    # Component 8: "off" or "modal"
    checker: str = field(default_factory=lambda: _env("CHECKER", "off"))
    checker_app: str = field(default_factory=lambda: _env("CHECKER_APP", "ghost-writer-checker"))

    # The review screen is served by the API itself (same origin), so no CORS is
    # needed. List extra origins here only for other clients.
    cors_origins: list[str] = field(
        default_factory=lambda: [o for o in _env("CORS_ORIGINS", "").split(",") if o]
    )
