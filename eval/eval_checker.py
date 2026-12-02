"""Does the Qwen checker help? WER on every keyed test page, with and without it.

Qwen is asked ONCE per page, about every word whose margin is below the largest
threshold tried. Its answers are then replayed for each (doubt threshold, checker
weight) pair, so the sweep costs one GPU call per page, not one per setting.

Diagnostics for the asked words (alignment to the key is approximate):
  right word in the choices / decoder already right / checker right,
  checker kept a right word / broke a right word / fixed a wrong word.

  python eval/eval_checker.py                         # needs the deployed checker (Modal)
  python eval/eval_checker.py --fake-checker          # plumbing test: checker repeats the decoder
Used by .github/workflows/eval-checker.yml.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from ghostwriter import intake  # noqa: E402
from ghostwriter.config import Settings  # noqa: E402
from ghostwriter.decoder import Decoder, DecoderWeights  # noqa: E402
from ghostwriter.doubt import ModalChecker, apply_vote, collect, validate_answer  # noqa: E402
from ghostwriter.lm import load_lm  # noqa: E402
from ghostwriter.lookup import CandidateLookup, normalize_word  # noqa: E402
from ghostwriter.reader import build_reader  # noqa: E402
from metrics import Score, align, score, tokens  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def flat(words: list[str]) -> tuple[list[str], list[int]]:
    """Output tokens as metrics.score sees them, and each word's first token index."""
    toks, first = [], []
    for w in words:
        first.append(len(toks))
        toks += tokens(w) or [w]
    return toks, first


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=None, help="reader model (default: GW_READER_MODEL)")
    ap.add_argument("--weights", default="0.25,0.5,1,2", help="checker weights to try")
    ap.add_argument("--thresholds", default="0.5,1,2", help="doubt thresholds (margin) to try")
    ap.add_argument("--fake-checker", action="store_true", help="answer with the decoder's own pick")
    args = ap.parse_args()
    weights = [float(x) for x in args.weights.split(",")]
    thresholds = [float(x) for x in args.thresholds.split(",")]

    s = Settings()
    model = args.reader or s.reader_model
    lookup = CandidateLookup(s.dictionaries, s.uncertainty, s.max_candidates)
    lm = load_lm(s.lm_path)
    lex = {t for ts in lookup._exact.values() for x in ts for t in normalize_word(x).split()}
    reader = build_reader(model, top_k=s.reader_top_k)
    base = Decoder(lm, DecoderWeights(s.w_reader, s.w_lm, 0.0), s.beam_size, s.doubt_threshold)
    checker = None if args.fake_checker else ModalChecker(s.checker_app)

    pages = sorted((ROOT / "data" / "test_pages").glob("*/key.txt"))
    if not pages:
        print("no keyed test pages", file=sys.stderr)
        return 1
    rows: dict[str, dict] = {"no checker": {}}
    diag = {"asked": 0, "answered": 0, "right_in_choices": 0, "decoder_right": 0,
            "checker_right": 0, "kept_right": 0, "broke_right": 0, "fixed_wrong": 0}
    per_page_words = {}

    for key_file in pages:
        name = key_file.parent.name
        key = key_file.read_text(encoding="utf-8-sig")
        seg = intake.segment(intake.load_gray((key_file.parent / "page.png").read_bytes()))
        guesses = reader.read([seg.crop(w) for ln in seg.lines for w in ln.words])
        lines, k = [], 0
        for li, ln in enumerate(seg.lines):
            g = guesses[k : k + len(ln.words)]
            crops = [seg.crop(w) for w in ln.words]
            k += len(ln.words)
            lattice = [lookup.candidates(x) for x in g]
            words = base.decode(lattice)
            lines.append((li, lattice, words, crops))

        out0 = [w.word for _, _, ws, _ in lines for w in ws]
        flags0 = [w.doubtful for _, _, ws, _ in lines for w in ws]
        rows["no checker"][name] = score(key, out0, flags0, lex)

        # Ask about every word below the largest threshold, once.
        items = []
        for li, lattice, words, crops in lines:
            probe = [w.model_copy(update={"doubtful": w.margin < max(thresholds)}) for w in words]
            items += collect(li, probe, crops)
        if args.fake_checker:
            answers = [it.choices.index(lines[it.line][2][it.position].word) + 1
                       if lines[it.line][2][it.position].word in it.choices else None for it in items]
        else:
            answers = checker.check(items) if items else []
            if items and all(a is None for a in answers):
                print(f"::error::checker gave no answers on {name} (is it deployed? see Modal logs)")
                return 2
        votes = {(it.line, it.position): validate_answer(a, len(it.choices)) for it, a in zip(items, answers)}

        # Diagnostics against the key (approximate word alignment).
        ref = tokens(key)
        toks, first = flat(out0)
        ref_of = {j: i for op, i, j in align(ref, toks) if j is not None and i is not None}
        pos = 0
        index_of = {}
        for li, _, words, _ in lines:
            for w in words:
                index_of[(li, w.index)] = pos
                pos += 1
        for it in items:
            diag["asked"] += 1
            idx = votes[(it.line, it.position)]
            j = first[index_of[(it.line, it.position)]]
            truth = ref[ref_of[j]] if j in ref_of else None
            if idx is None or truth is None:
                continue
            diag["answered"] += 1
            mine = lines[it.line][2][it.position].word
            pick = it.choices[idx]
            diag["right_in_choices"] += truth in it.choices
            diag["decoder_right"] += mine == truth
            diag["checker_right"] += pick == truth
            diag["kept_right"] += mine == truth and pick == truth
            diag["broke_right"] += mine == truth and pick != truth
            diag["fixed_wrong"] += mine != truth and pick == truth

        # Replay the votes for each setting.
        for t in thresholds:
            for wgt in weights:
                dec = Decoder(lm, DecoderWeights(s.w_reader, s.w_lm, wgt), s.beam_size, s.doubt_threshold)
                out, flags = [], []
                for li, lattice, words, _ in lines:
                    lat = list(lattice)
                    touched = False
                    for w in words:
                        idx = votes.get((li, w.index))
                        if idx is not None and w.margin < t:
                            lat[w.index] = apply_vote(lat[w.index], idx)
                            touched = True
                    ws = dec.decode(lat) if touched else words
                    out += [w.word for w in ws]
                    flags += [w.doubtful for w in ws]
                rows.setdefault(f"checker, margin < {t:g}, weight {wgt:g}", {})[name] = score(key, out, flags, lex)
        per_page_words[name] = len(tokens(key))

    names = list(per_page_words)
    md = [f"Reader: `{model}`. Pages: {', '.join(f'{n} ({per_page_words[n]} words)' for n in names)}.",
          f"Checker: {'FAKE (repeats the decoder)' if args.fake_checker else 'Qwen3-VL-2B on Modal'}; "
          f"app default today: margin < {s.doubt_threshold:g}, weight {s.w_checker:g}.", "",
          "| Setting | WER (all pages) | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    result = {"reader": model, "fake_checker": args.fake_checker, "rows": {}, "diagnostics": diag}
    for row, per in rows.items():
        total = Score()
        for sc in per.values():
            total.add(sc)
        result["rows"][row] = {"all": total.as_row()["wer"], **{n: per[n].as_row()["wer"] for n in names}}
        md.append(f"| {row} | {total.as_row()['wer']:.3f} | " + " | ".join(f"{per[n].as_row()['wer']:.3f}" for n in names) + " |")
    a = max(1, diag["answered"])
    md += ["", f"Words asked: {diag['asked']}, answered and alignable: {diag['answered']}.",
           "", "| Of the answered words | Share |", "|---|---|"]
    for k, label in [("right_in_choices", "right word was in the choices"),
                     ("decoder_right", "decoder was already right"),
                     ("checker_right", "checker picked the right word"),
                     ("kept_right", "checker kept a right word"),
                     ("broke_right", "checker BROKE a right word"),
                     ("fixed_wrong", "checker FIXED a wrong word")]:
        md.append(f"| {label} | {diag[k] / a:.2f} ({diag[k]}) |")
    text = "\n".join(md) + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = "checker_eval_fake" if args.fake_checker else "checker_eval"
    (RESULTS / f"{stem}.md").write_text(text, encoding="utf-8")
    (RESULTS / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
