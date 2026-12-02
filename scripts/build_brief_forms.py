"""Build backend/ghostwriter/data/brief_forms_1916.tsv: common words that the 1916
Gregg Shorthand Dictionary leaves out (they are taught as "brief forms" in the manual).

Source: Grascii's `preanniversary-phrases` dictionary (the 1924 Gregg Shorthand Phrase
Book, written in the 1916 system), MIT. A phrase's outline is its words' outlines joined,
so when every other word of a phrase is known, the rest of the outline is the missing
word's form: "Was The" = OSTH and "the" = TH, so "was" = OS. Each phrase is one vote.

Kept: the winning form has >= 2 votes and >= half of all votes, AND either the word is a
function word (closed class), or its form is not a phrase-only shortcut (form at least a
third as long as the word: rejects "able" = A, "dollars" = D from "I am able", "a dollar").
Plus HAND_ADDED entries, each with its reason. Never uses test-page text.

  python scripts/build_brief_forms.py          # writes the TSV and prints it
"""
from __future__ import annotations

import collections
import glob
import os
from pathlib import Path

import grascii

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "backend" / "ghostwriter" / "data" / "brief_forms_1916.tsv"

FUNCTION_WORDS = set("""
a an the i me my we us our you your yours he him his she her it its they them their
be been being is am are was were has have had having do does did done
in on at by as of to for from with into upon about before after ago
and or but nor so than that what which who when where why how
no not any some each every all both this these those per because
""".split())

# Entries the phrase book cannot give (no clean votes), with the reason.
HAND_ADDED = [
    ("A", "a", "article: small a-circle (Gregg manual brief form); phrase book only has number phrases"),
    ("A", "an", "article: written like a (Gregg manual brief form)"),
]


def _load(name: str) -> list[tuple[str, str]]:
    base = os.path.join(os.path.dirname(grascii.__file__), "dictionary", name)
    out = []
    for fn in sorted(glob.glob(os.path.join(base, "*"))):
        if os.path.isdir(fn) or fn.endswith(".py"):
            continue
        with open(fn, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(maxsplit=1)
                if len(parts) == 2:
                    out.append((parts[0], parts[1].lower()))
    return out


def derive() -> list[tuple[str, str, int, int]]:
    words, phrases = _load("preanniversary"), _load("preanniversary-phrases")
    known: dict[str, set[str]] = collections.defaultdict(set)
    for g, w in words + phrases:
        known[w].add(g)
    in_dictionary = {w for _, w in words}
    derived: dict[str, str] = {}
    result: dict[str, tuple[str, int, int]] = {}
    for _ in range(3):  # derived forms unlock more phrases; 3 rounds reach a fixed point
        votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for g, phrase in phrases:
            toks = phrase.split()
            for k in range(1, len(toks)):
                left, right = " ".join(toks[:k]), " ".join(toks[k:])
                lforms = known.get(left, set()) | ({derived[left]} if left in derived else set())
                rforms = known.get(right, set()) | ({derived[right]} if right in derived else set())
                if k == 1 and left not in in_dictionary:
                    for f in rforms:
                        if g.endswith(f) and len(g) > len(f):
                            votes[left][g[: -len(f)]] += 1
                if k == len(toks) - 1 and right not in in_dictionary:
                    for f in lforms:
                        if g.startswith(f) and len(g) > len(f):
                            votes[right][g[len(f):]] += 1
        result = {}
        for w, c in votes.items():
            (form, n), total = c.most_common(1)[0], sum(c.values())
            if n >= 2 and n / total >= 0.5:
                result[w] = (form, n, total)
        derived = {w: v[0] for w, v in result.items()}
    kept = []
    for w, (form, n, total) in result.items():
        letters = len(form.replace("'", "").replace("^", "").replace("~", "").replace("(", "").replace(")", ""))
        if w in FUNCTION_WORDS or 3 * letters >= len(w):
            kept.append((form, w, n, total))
    return sorted(kept, key=lambda r: (-r[2], r[1]))


def main() -> None:
    rows = derive()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# grascii\tword\tsource\tvotes",
             "# Built by scripts/build_brief_forms.py from Grascii preanniversary-phrases (MIT)."]
    lines += [f"{g}\t{w}\tphrase-book\t{n}/{t}" for g, w, n, t in rows]
    lines += [f"{g}\t{w}\thand-added: {why}\t-" for g, w, why in HAND_ADDED]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} derived + {len(HAND_ADDED)} hand-added -> {OUT.relative_to(ROOT)}")
    for g, w, n, t in rows:
        print(f"  {w:14s} {g:8s} {n}/{t}")


if __name__ == "__main__":
    main()
