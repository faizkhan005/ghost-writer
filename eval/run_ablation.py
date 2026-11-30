"""Ablation table on the hand-keyed test pages (QR-2).

Each added stage must lower WER:
  reader only      best Grascii per word, first dictionary match
  + lookup         top-5 spellings through Grascii Search, best reader+lookup score
  + KenLM decoder  sentence context (Option A)
  + checker        Qwen3-VL-2B on doubtful words (Option C), only with --checker
  baseline B       Qwen3-VL-2B reading lines as shipped (eval/baseline_b.py output)

Test pages live in data/test_pages/<name>/ with page.png, key.txt and SOURCE.md.
They are TEST ONLY: never trained on, never put into the LM corpus (data_guard.py).

Usage
  python eval/run_ablation.py                 # real reader (GW_READER settings)
  python eval/run_ablation.py --demo          # bundled demo page, hand-keyed reader guesses
  python eval/run_ablation.py --checker       # include the Modal checker row
Writes eval/results/latest.json and eval/results/ablation.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from metrics import Score, score  # noqa: E402

from ghostwriter import intake  # noqa: E402
from ghostwriter.config import Settings  # noqa: E402
from ghostwriter.decoder import UNKNOWN, Decoder, DecoderWeights  # noqa: E402
from ghostwriter.doubt import ModalChecker, NullChecker  # noqa: E402
from ghostwriter.lm import load_lm  # noqa: E402
from ghostwriter.lookup import CandidateLookup, normalize_word  # noqa: E402
from ghostwriter.pipeline import GhostWriter  # noqa: E402
from ghostwriter.reader import GreggVisionReader, StaticReader  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def load_pages(demo: bool) -> list[dict]:
    if demo:
        d = ROOT / "data" / "demo"
        g = json.loads((d / "reader_guesses.json").read_text(encoding="utf-8"))
        return [{"name": "demo", "image": d / "page.png", "key": "\n".join(g["lines"]),
                 "guesses": g["words"]}]
    pages = []
    for p in sorted((ROOT / "data" / "test_pages").glob("*/key.txt")):
        pages.append({"name": p.parent.name, "image": p.parent / "page.png",
                      "key": p.read_text(encoding="utf-8"), "guesses": None})
    return pages


def lexicon(lookup: CandidateLookup) -> set[str]:
    return {t for ts in lookup._exact.values() for x in ts for t in normalize_word(x).split()}


def run(demo: bool, use_checker: bool) -> dict:
    s = Settings()
    lookup = CandidateLookup(s.dictionaries, s.uncertainty, s.max_candidates)
    lm = load_lm(s.lm_path)
    lex = lexicon(lookup)
    full = Decoder(lm, DecoderWeights(s.w_reader, s.w_lm, s.w_checker), s.beam_size, s.doubt_threshold)
    no_lm = Decoder(lm, DecoderWeights(s.w_reader, 0.0, 0.0), 1, s.doubt_threshold)
    real_reader = None if demo else GreggVisionReader(s.reader_model, s.reader_top_k)

    rows = {k: Score() for k in ["reader only", "+ candidate lookup", "+ KenLM decoder"]}
    if use_checker:
        rows["+ constrained checker"] = Score()
    pages = load_pages(demo)
    if not pages:
        raise SystemExit("No keyed test pages in data/test_pages/. Add 3-5 (see data/test_pages/README.md) or use --demo.")

    for page in pages:
        gray = intake.load_gray(page["image"].read_bytes())
        seg = intake.segment(gray)
        crops = [seg.crop(w) for ln in seg.lines for w in ln.words]
        reader = StaticReader(page["guesses"]) if page["guesses"] else real_reader
        guesses = reader.read(crops)

        # reader only: top-1 spelling, first exact dictionary match
        words = []
        for g in guesses:
            hits = lookup.search(g[0].grascii, 0) if g else []
            words.append(normalize_word(hits[0][1]) if hits else UNKNOWN)
        rows["reader only"].add(score(page["key"], words, [False] * len(words), lex))

        # + lookup and + LM, line by line
        k = 0
        lw, lf, fw, ff = [], [], [], []
        for ln in seg.lines:
            lattice = [lookup.candidates(g) for g in guesses[k : k + len(ln.words)]]
            k += len(ln.words)
            for w in no_lm.decode(lattice):
                lw.append(w.word); lf.append(w.doubtful)
            for w in full.decode(lattice):
                fw.append(w.word); ff.append(w.doubtful)
        rows["+ candidate lookup"].add(score(page["key"], lw, lf, lex))
        rows["+ KenLM decoder"].add(score(page["key"], fw, ff, lex))

        if use_checker:
            gw = GhostWriter(StaticReader([[(x.grascii, x.prob) for x in g] for g in guesses]),
                             lookup, full, ModalChecker(s.checker_app))
            res = gw.read_page(gray)
            cw = [w.word for ln in res.lines for w in ln.words]
            cf = [w.doubtful for ln in res.lines for w in ln.words]
            rows["+ constrained checker"].add(score(page["key"], cw, cf, lex))

    out = {"demo": demo, "pages": [p["name"] for p in pages],
           "settings": {"w_reader": s.w_reader, "w_lm": s.w_lm, "w_checker": s.w_checker,
                        "doubt_threshold": s.doubt_threshold, "lm": Path(s.lm_path).name},
           "rows": {k: v.as_row() for k, v in rows.items()}}
    baseline_b = RESULTS / "baseline_b.json"
    if baseline_b.exists() and not demo:
        out["rows"]["baseline B (Qwen3-VL-2B as shipped)"] = json.loads(baseline_b.read_text())["row"]
    return out


def to_markdown(res: dict) -> str:
    lines = ["| System | WER | Fluent but wrong (%) | Errors flagged (%) |", "|---|---|---|---|"]
    for name, r in res["rows"].items():
        lines.append(f"| {name} | {r['wer']:.3f} | {100 * r['fluent_but_wrong']:.1f} | {100 * r['errors_flagged']:.1f} |")
    tag = " (DEMO: hand-keyed reader guesses, not a reported result)" if res["demo"] else ""
    return f"Pages: {', '.join(res['pages'])}{tag}\n\n" + "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--checker", action="store_true")
    args = ap.parse_args()
    res = run(args.demo, args.checker)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = "demo.json" if args.demo else "latest.json"
    (RESULTS / name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (RESULTS / name.replace(".json", ".md")).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
