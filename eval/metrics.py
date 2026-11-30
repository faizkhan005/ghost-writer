"""Metrics for the ablation table (architecture doc, "Training and evaluation plan").

WER            (substitutions + deletions + insertions) / reference words
fluent_wrong   share of wrong output words that are real dictionary English and
               were NOT flagged: the errors a reader would not notice
errors_flagged share of wrong output words the app shaded as doubtful
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_TOK = re.compile(r"[a-z']+")


def tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment -> ops ('ok'|'sub'|'del'|'ins', ref_i, hyp_j)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


@dataclass
class Score:
    ref_words: int = 0
    errors: int = 0
    wrong_out: int = 0
    fluent_wrong: int = 0
    flagged_wrong: int = 0

    def add(self, other: "Score") -> None:
        for k in self.__dict__:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def as_row(self) -> dict:
        return {
            "wer": self.errors / self.ref_words if self.ref_words else 0.0,
            "fluent_but_wrong": self.fluent_wrong / self.wrong_out if self.wrong_out else 0.0,
            "errors_flagged": self.flagged_wrong / self.wrong_out if self.wrong_out else 0.0,
            "ref_words": self.ref_words,
        }


def score(ref_text: str, hyp_words: list[str], hyp_flags: list[bool], lexicon: set[str]) -> Score:
    """``hyp_words`` and ``hyp_flags`` are parallel: one flag per output word."""
    ref = tokens(ref_text)
    flat_words, flat_flags = [], []
    for w, f in zip(hyp_words, hyp_flags):
        for t in tokens(w) or [w]:
            flat_words.append(t)
            flat_flags.append(f)
    s = Score(ref_words=len(ref))
    for op, _, j in align(ref, flat_words):
        if op == "ok":
            continue
        s.errors += 1
        if j is not None:
            s.wrong_out += 1
            if flat_flags[j]:
                s.flagged_wrong += 1
            elif flat_words[j] in lexicon:
                s.fluent_wrong += 1
    return s
