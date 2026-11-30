"""Component 6a - Sentence scorer.

The decoder only needs: start a sentence, add a token, end a sentence, each
returning a natural-log probability. Two backends share that interface:

  KenLMModel     the plan's 5-gram, built with KenLM's lmplz on public-domain
                 1890-1930 letters (see training/build_kenlm.md). Used when the
                 ``kenlm`` package is installed and GW_LM_PATH is an .arpa/.bin.
  WittenBellLM   a pure-Python interpolated trigram, trained from a text file
                 at start-up. Zero install, so laptops and CI always work.

A language model here only scores; it never proposes words (steering: product.md).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Protocol

LN10 = math.log(10)
_TOKEN = re.compile(r"[a-z']+")
_SENT = re.compile(r"[.!?;\n]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def sentences(text: str) -> list[list[str]]:
    return [t for t in (tokenize(s) for s in _SENT.split(text)) if t]


class LanguageModel(Protocol):
    def begin(self) -> Any: ...
    def advance(self, state: Any, token: str) -> tuple[float, Any]: ...
    def end(self, state: Any) -> float: ...


def score_words(lm: LanguageModel, state: Any, word: str) -> tuple[float, Any]:
    """Score a candidate that may be a phrase ("at this time")."""
    total = 0.0
    for tok in tokenize(word) or [word.lower()]:
        lp, state = lm.advance(state, tok)
        total += lp
    return total, state


def sentence_logprob(lm: LanguageModel, words: list[str]) -> float:
    state = lm.begin()
    total = 0.0
    for w in words:
        lp, state = score_words(lm, state, w)
        total += lp
    return total + lm.end(state)


class WittenBellLM:
    BOS, EOS = "<s>", "</s>"

    def __init__(self, sents: list[list[str]], order: int = 3):
        self.order = order
        self.counts: list[dict[tuple[str, ...], Counter]] = [defaultdict(Counter) for _ in range(order)]
        for s in sents:
            toks = [self.BOS] * (order - 1) + s + [self.EOS]
            for i in range(order - 1, len(toks)):
                for n in range(order):  # n = history length
                    hist = tuple(toks[i - n : i])
                    self.counts[n][hist][toks[i]] += 1
        uni = self.counts[0][()]
        self.vocab_size = len(uni) + 1  # + <unk>
        self.total = sum(uni.values())
        self._cache: dict[tuple[tuple[str, ...], str], float] = {}

    @classmethod
    def from_file(cls, path: str | Path, order: int = 3) -> "WittenBellLM":
        return cls(sentences(Path(path).read_text(encoding="utf-8")), order)

    def _prob(self, hist: tuple[str, ...], w: str) -> float:
        key = (hist, w)
        if key in self._cache:
            return self._cache[key]
        if not hist:
            p = (self.counts[0][()][w] + 1) / (self.total + self.vocab_size)
        else:
            lower = self._prob(hist[1:], w)
            c = self.counts[len(hist)].get(hist)
            if not c:
                p = lower
            else:
                n_h, t_h = sum(c.values()), len(c)
                p = (c[w] + t_h * lower) / (n_h + t_h)
        self._cache[key] = p
        return p

    def begin(self) -> tuple[str, ...]:
        return (self.BOS,) * (self.order - 1)

    def advance(self, state: tuple[str, ...], token: str) -> tuple[float, tuple[str, ...]]:
        lp = math.log(self._prob(state, token))
        return lp, (state + (token,))[-(self.order - 1):]

    def end(self, state: tuple[str, ...]) -> float:
        return math.log(self._prob(state, self.EOS))


class KenLMModel:
    def __init__(self, path: str | Path):
        import kenlm  # optional dependency

        self._kenlm = kenlm
        self.model = kenlm.Model(str(path))

    def begin(self):
        s = self._kenlm.State()
        self.model.BeginSentenceWrite(s)
        return s

    def advance(self, state, token: str):
        out = self._kenlm.State()
        return self.model.BaseScore(state, token, out) * LN10, out

    def end(self, state) -> float:
        out = self._kenlm.State()
        return self.model.BaseScore(state, "</s>", out) * LN10


def load_lm(path: str | Path) -> LanguageModel:
    p = Path(path)
    if p.suffix in {".arpa", ".bin", ".klm"}:
        return KenLMModel(p)
    return WittenBellLM.from_file(p)
