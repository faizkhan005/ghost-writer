"""Build data/demo/: a demo page plus hand-keyed reader guesses.

Default mode draws one smooth stroke per word, so intake has realistic gaps
to cut. These strokes are NOT real Gregg outlines.
--from-dataset DIR pastes real outline images from a local copy of the MIT
gregg-preanniversary-words dataset (one PNG per word, named <longhand>.png).

Reader guesses are the word's true Grascii (from Grascii's reverse dictionary)
mixed with plausible wrong spellings, so the decoder has real ambiguity to
resolve. "write" deliberately gets "RAT" as its top guess: context must fix it.

Usage:  python scripts/make_demo_page.py [--from-dataset DIR]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from ghostwriter.lookup import CandidateLookup, normalize_word  # noqa: E402

LINES = [
    "please write to you soon",
    "thank you for your letter of the first",
    "glad to hear from you",
]
FORCED = {"write": [("RAT", 0.5), ("RI", 0.3), ("RET", 0.2)]}
VOWELS = "AEIOU"


def true_grascii(lookup: CandidateLookup, word: str) -> str:
    for g in lookup.reverse(word):
        if any(normalize_word(t) == normalize_word(word) for _, t in lookup.search(g, 0)):
            return g
    raise SystemExit(f"'{word}' is not in the 1916 dictionary; pick another demo word")


def distractors(g: str, rng: random.Random) -> list[str]:
    out = set()
    for i, ch in enumerate(g):
        if ch in VOWELS:
            out.add(g[:i] + rng.choice([v for v in VOWELS if v != ch]) + g[i + 1:])
    if len(g) > 1:
        out.add(g[:-1])
    return sorted(out)[:2]


def draw_stroke(rng: random.Random, w: int, h: int) -> np.ndarray:
    tile = np.full((h, w), 255, np.uint8)
    pts = []
    for i in range(6):
        x = int(4 + i * (w - 8) / 5)
        y = int(h / 2 + rng.uniform(-0.3, 0.3) * h)
        pts.append((x, y))
    curve = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(tile, [curve], False, 0, thickness=3, lineType=cv2.LINE_AA)
    return tile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-dataset", type=Path)
    args = ap.parse_args()
    rng = random.Random(1916)
    lookup = CandidateLookup(uncertainty=1)

    line_h, gap, margin = 60, 40, 50
    tiles, guesses = [], []
    for text in LINES:
        row = []
        for word in text.split():
            if args.from_dataset and (args.from_dataset / f"{word}.png").exists():
                tile = cv2.imread(str(args.from_dataset / f"{word}.png"), cv2.IMREAD_GRAYSCALE)
            else:
                tile = draw_stroke(rng, 30 + 12 * len(word), line_h)
            row.append(tile)
            if word.lower() in FORCED:
                guesses.append(FORCED[word.lower()])
            else:
                g = true_grascii(lookup, word)
                p = round(rng.uniform(0.45, 0.8), 2)
                ds = distractors(g, rng)
                rest = (1 - p) / max(1, len(ds))
                guesses.append([(g, p)] + [(d, round(rest, 3)) for d in ds])
        tiles.append(row)

    width = max(sum(t.shape[1] for t in r) + gap * (len(r) - 1) for r in tiles) + 2 * margin
    height = len(tiles) * (line_h + 50) + 2 * margin
    page = np.full((height, width), 250, np.uint8)
    y = margin
    for row in tiles:
        x = margin
        for t in row:
            th, tw = t.shape
            page[y : y + th, x : x + tw] = np.minimum(page[y : y + th, x : x + tw], t)
            x += tw + gap
        y += line_h + 50

    out = ROOT / "data" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "page.png"), page)
    (out / "reader_guesses.json").write_text(json.dumps(
        {"lines": LINES, "words": guesses}, indent=1), encoding="utf-8")
    print(f"wrote {out / 'page.png'} and reader_guesses.json ({len(guesses)} words)")


if __name__ == "__main__":
    main()
