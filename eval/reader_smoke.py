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
PHRASES = "grascii/gregg-preanniversary-phrases"  # MIT; 3,477 joined phrase outlines, same columns

# CAVEAT: the base grascii/gregg-vision-v0.2.1 was trained on this same dataset, so
# these "held-out" words are not new to it (or to anything fine-tuned from it). Clean
# scores here measure fit, not generalisation. Use --augment for a fairer robustness
# check, and the keyed book pages (eval/run_ablation.py) for the real result.


def canonical(grascii: str) -> str:
    """Stroke spelling without separators or spaces, upper case: A-B-A-K -> ABAK."""
    return "".join(ch for ch in grascii.upper() if ch not in "- ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu", help="cuda on Colab/Kaggle for PyTorch models")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. base or finetuned")
    ap.add_argument("--augment", action="store_true",
                    help="distort the test images like a real scan (tilt, scale, stroke width, blur, noise)")
    ap.add_argument("--dataset", choices=["words", "phrases", "phrases_test"], default="words",
                    help="phrases = a sample of all 1924 phrase-book outlines (unseen by v1/v2 readers); "
                         "phrases_test = the 20%% held out from every reader, including v3 (the honest benchmark)")
    ap.add_argument("--top-k", type=int, default=10, help="stroke spellings per outline (the app uses 10)")
    ap.add_argument("--max-candidates", type=int, default=20, help="candidate list size (the app uses 20)")
    args = ap.parse_args()
    try:
        from datasets import load_dataset

        from ghostwriter.config import Settings
        from ghostwriter.lookup import CandidateLookup, normalize_word
        from ghostwriter.reader import build_reader
    except ImportError as exc:
        print(f"reader-smoke skipped: {exc}. Install backend[reader] and datasets.")
        return 0

    s = Settings()
    if args.dataset == "phrases":
        ds = load_dataset(PHRASES, split="train")
        import random

        idx = sorted(random.Random(1924).sample(range(len(ds)), min(args.n, len(ds))))
    elif args.dataset == "phrases_test":
        from splits import phrase_split_of

        ds = load_dataset(PHRASES, split="train")
        idx = [i for i, w in enumerate(ds["longhand"]) if phrase_split_of(w) == "test"][: args.n]
    else:
        ds = load_dataset(DATASET, split="train")
        idx = [i for i, w in enumerate(ds["longhand"]) if split_of(w) == "test"][: args.n]
    test = [ds[i] for i in idx]  # decode only the images we score
    reader = build_reader(args.model or s.reader_model, top_k=args.top_k, device=args.device)
    lookup = CandidateLookup(s.dictionaries, 1, args.max_candidates)
    crops = [np.array(r["image"].convert("L")) for r in test]
    if args.augment:  # scan-like distortions the model has not seen on these words
        import random

        sys.path.insert(0, str(ROOT / "training"))
        from finetune_reader import augment

        rng = random.Random(7)  # fixed, so base and fine-tuned see the same distortions
        crops = [augment(c, rng) for c in crops]
    guesses = reader.read(crops)
    top1 = top5 = recall5 = 0
    for r, g in zip(test, guesses):
        # The dataset writes strokes with hyphens (A-B-A-K); the model's tokenizer
        # drops them when it decodes (ABAK). Compare both without separators.
        target = canonical(r["grascii_normalized"])
        spellings = [canonical(x.grascii) for x in g]
        top1 += bool(spellings) and spellings[0] == target
        top5 += target in spellings
        recall5 += normalize_word(r["longhand"]) in {c.word for c in lookup.candidates(g)}
    n = len(test)
    out = {"model": args.model or s.reader_model, "dataset": args.dataset, "augmented": args.augment,
           "top_k": args.top_k, "max_candidates": args.max_candidates, "n": n,
           "grascii_top1": top1 / n,
           "grascii_top5": top5 / n, "english_recall_at5": recall5 / n}
    print(json.dumps(out, indent=2))
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    name = f"reader_smoke{'_' + args.tag if args.tag else ''}.json"
    (ROOT / "eval" / "results" / name).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
