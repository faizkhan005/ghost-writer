"""Option B baseline: Qwen3-VL-2B reads whole lines as shipped, no candidate list.

This is the row that shows why we built C: if it writes confident, fluent,
wrong English, that is the failure we must avoid for letters and archives.
Free-text output has no word-level doubt flags, so errors_flagged is 0 by design.

Needs the checker app deployed (modal deploy checker_service/app.py).
Usage: python eval/baseline_b.py   ->  eval/results/baseline_b.json
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from metrics import Score, score, tokens  # noqa: E402

from ghostwriter import intake  # noqa: E402
from ghostwriter.lookup import CandidateLookup, normalize_word  # noqa: E402


def main() -> int:
    import modal

    checker = modal.Cls.from_name("ghost-writer-checker", "Checker")()
    lookup = CandidateLookup()
    lexicon = {t for ts in lookup._exact.values() for x in ts for t in normalize_word(x).split()}
    total = Score()
    pages = sorted((ROOT / "data" / "test_pages").glob("*/key.txt"))
    if not pages:
        print("No keyed test pages yet (data/test_pages/).")
        return 1
    transcripts = {}
    for key in pages:
        seg = intake.segment(intake.load_gray((key.parent / "page.png").read_bytes()))
        hyp = []
        for ln in seg.lines:
            band = seg.image[ln.y : ln.y + ln.h]
            ok, buf = cv2.imencode(".png", band)
            hyp.append(checker.read_line.remote(base64.b64encode(buf.tobytes()).decode()))
        words = [w for line in hyp for w in tokens(line)]
        total.add(score(key.read_text(encoding="utf-8"), words, [False] * len(words), lexicon))
        transcripts[key.parent.name] = hyp
    out = {"row": total.as_row(), "transcripts": transcripts}
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval" / "results" / "baseline_b.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["row"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
