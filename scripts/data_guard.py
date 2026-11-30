"""Data guard (QR-6, steering: data-policy.md). Exit 1 with reasons if:

1. an image anywhere in the repo sits in a folder with no SOURCE.md
   (every image needs a recorded public-domain or own-work source), or
2. a test-page key, or any line of one, appears under training/ or in the LM
   corpus data/lm/ (test pages are test only, never trained on), or
3. a file under training/ was copied from data/test_pages/ (same bytes).

Run by the Kiro "data-guard" hook when the agent stops, before commits, and in CI.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "dist", "__pycache__", ".pytest_cache"}
TEST_PAGES = ROOT / "data" / "test_pages"
GUARDED = [ROOT / "training", ROOT / "data" / "lm"]


def walk(base: Path):
    for p in base.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            yield p


def main() -> int:
    problems: list[str] = []

    for img in (p for p in walk(ROOT) if p.suffix.lower() in IMAGE_EXT):
        if not (img.parent / "SOURCE.md").exists():
            problems.append(f"no SOURCE.md next to image: {img.relative_to(ROOT)}")

    key_lines: set[str] = set()
    key_hashes: set[str] = set()
    for f in TEST_PAGES.rglob("*") if TEST_PAGES.exists() else []:
        if f.is_file():
            key_hashes.add(hashlib.sha256(f.read_bytes()).hexdigest())
            if f.name == "key.txt":
                for line in f.read_text(encoding="utf-8").splitlines():
                    norm = " ".join(line.lower().split())
                    if len(norm.split()) >= 6:  # long enough to be a real leak
                        key_lines.add(norm)

    for base in GUARDED:
        if not base.exists():
            continue
        for f in walk(base):
            if hashlib.sha256(f.read_bytes()).hexdigest() in key_hashes:
                problems.append(f"test-page file copied into {f.relative_to(ROOT)}")
            if f.suffix in {".txt", ".jsonl", ".csv", ".json", ".md"} and key_lines:
                text = " ".join(f.read_text(encoding="utf-8", errors="ignore").lower().split())
                for kl in key_lines:
                    if kl in text:
                        problems.append(f"test-page key text found in {f.relative_to(ROOT)}: '{kl[:40]}...'")
                        break

    if problems:
        print("DATA GUARD FAILED", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("data guard: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
