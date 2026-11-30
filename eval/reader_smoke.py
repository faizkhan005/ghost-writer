"""Reader smoke eval (QR-1, Nov 28 go/no-go): score N held-out words.

Reports Grascii exact match at top-1 and top-5, and English word recall at
top-5 after Grascii Search. Uses the shared word split in eval/splits.py.

Needs: pip install -e "backend[reader]" datasets
Usage: python eval/reader_smoke.py [--n 200] [--model grascii/gregg-vision-v0.2.1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))
from splits import split_of  # noqa: E402

DATASET = "grascii/gregg-preanniversary-words"  # MIT; columns: image, grascii_normalized, longhand


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu", help="cuda on Colab/Kaggle for PyTorch models")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. base or finetuned")
    args = ap.parse_args()
    try:
        from datasets import load_dataset

        from ghostwriter.config import Settings
        from ghostwriter.lookup import CandidateLookup, normalize_word
        from ghostwriter.reader import GreggVisionReader
    except ImportError as exc:
        print(f"reader-smoke skipped: {exc}. Install backend[reader] and datasets.")
        return 0

    s = Settings()
    ds = load_dataset(DATASET, split="train")
    idx = [i for i, w in enumerate(ds["longhand"]) if split_of(w) == "test"][: args.n]
    test = [ds[i] for i in idx]  # decode only the images we score
    reader = GreggVisionReader(args.model or s.reader_model, top_k=5, device=args.device)
    lookup = CandidateLookup(s.dictionaries, 1, 10)
    crops = [np.array(r["image"].convert("L")) for r in test]
    guesses = reader.read(crops)
    top1 = top5 = recall5 = 0
    for r, g in zip(test, guesses):
        spellings = [x.grascii for x in g]
        top1 += bool(spellings) and spellings[0] == r["grascii_normalized"].upper()
        top5 += r["grascii_normalized"].upper() in spellings
        recall5 += normalize_word(r["longhand"]) in {c.word for c in lookup.candidates(g)}
    n = len(test)
    out = {"model": args.model or s.reader_model, "n": n, "grascii_top1": top1 / n,
           "grascii_top5": top5 / n, "english_recall_at5": recall5 / n}
    print(json.dumps(out, indent=2))
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    name = f"reader_smoke{'_' + args.tag if args.tag else ''}.json"
    (ROOT / "eval" / "results" / name).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
