"""Component 5 - Candidate lookup (Grascii Search, MIT).

Turns each reader guess (a Grascii spelling) into the English words it could
be. Example: "RAT" -> Rate, Writ, Ride, Late ...

Score of one candidate = log(reader prob) - LOOKUP_PENALTY * edit distance
between the guessed spelling and the dictionary spelling. An exact dictionary
match costs nothing; fuzzier matches found at uncertainty 1-2 cost more.

Spec: .kiro/specs/candidate-lookup
Properties (tests/test_lookup_properties.py):
  P-LOOKUP-1  round trip: searching any dictionary entry's Grascii returns that word (FR-4)
  P-LOOKUP-2  same input twice -> same candidates (deterministic)
  P-LOOKUP-3  at most max_candidates, sorted by score, no duplicate words
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable

from .models import Candidate, ReaderGuess

LOOKUP_PENALTY = 0.5


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize_word(translation: str) -> str:
    w = translation.strip().lower()
    return " ".join("I" if t == "i" else t for t in w.split())


class CandidateLookup:
    def __init__(self, dictionaries: list[str] | None = None, uncertainty: int = 1,
                 max_candidates: int = 10):
        from grascii.searchers import GrasciiSearcher, ReverseSearcher

        kwargs = {"dictionaries": dictionaries} if dictionaries else {}
        self._searcher = GrasciiSearcher(**kwargs)
        self._reverse = ReverseSearcher(**kwargs)
        self.uncertainty = uncertainty
        self.max_candidates = max_candidates
        self._search = lru_cache(maxsize=8192)(self._search_uncached)
        self._exact = self._build_exact_index()

    def _build_exact_index(self) -> dict[str, list[str]]:
        """grascii -> translations, straight from the dictionary files.

        Grascii 0.11.0 crashes building its regex for spellings that contain the
        disjoiner "\\" (A\\D Anno Domini, K\\T Quantity, V\\V Vice Versa), so
        exact matches are served from this index and fuzzy ones from Grascii.
        Found by the round-trip property test (P-LOOKUP-1).
        """
        from grascii.grammar import HARD_CHARACTERS

        index: dict[str, list[str]] = {}
        for dictionary in self._searcher.dictionaries:
            for letter in sorted(HARD_CHARACTERS):
                try:
                    fh = dictionary.open(letter)
                except FileNotFoundError:
                    continue
                with fh:
                    for line in fh:
                        parts = line.strip().split(maxsplit=1)
                        if len(parts) == 2:
                            index.setdefault(parts[0].upper(), []).append(parts[1])
        return index

    # ------------------------------------------------------------ raw search
    def _search_uncached(self, grascii: str, uncertainty: int) -> tuple[tuple[str, str], ...]:
        seen: dict[tuple[str, str], None] = {}
        for translation in self._exact.get(grascii, []):
            seen.setdefault((grascii, translation), None)
        try:
            results = self._searcher.sorted_search(
                grascii=grascii, uncertainty=uncertainty, interpretation="all"
            ) or []
        except Exception:  # spelling Grascii cannot parse: exact hits only
            results = []
        for r in results:
            seen.setdefault((r.entry.grascii, r.entry.translation), None)
        return tuple(seen)

    def search(self, grascii: str, uncertainty: int | None = None) -> list[tuple[str, str]]:
        """(dictionary grascii, english) pairs for one spelling."""
        u = self.uncertainty if uncertainty is None else uncertainty
        return list(self._search(grascii.strip().upper(), u))

    def reverse(self, word: str) -> list[str]:
        """Grascii spellings of an English word (used by the MCP server and tests)."""
        return [r.entry.grascii for r in (self._reverse.sorted_search(reverse=word) or [])]

    # ------------------------------------------------------------ candidates
    def candidates(self, guesses: Iterable[ReaderGuess]) -> list[Candidate]:
        best: dict[str, Candidate] = {}
        for guess in guesses:
            if guess.prob <= 0:
                continue
            log_p = math.log(guess.prob)
            for dict_grascii, translation in self.search(guess.grascii):
                word = normalize_word(translation)
                penalty = LOOKUP_PENALTY * edit_distance(guess.grascii.upper(), dict_grascii.upper())
                score = log_p - penalty
                src = f"reader:{guess.grascii}->dict:{dict_grascii}"
                old = best.get(word)
                if old is None or score > old.base_score:
                    sources = ([src] + (old.sources if old else []))[:4]
                    best[word] = Candidate(word=word, grascii=dict_grascii, reader_prob=guess.prob,
                                           lookup_penalty=penalty, base_score=score, sources=sources)
                elif src not in old.sources and len(old.sources) < 4:
                    old.sources.append(src)
        ranked = sorted(best.values(), key=lambda c: (-c.base_score, c.word))
        return ranked[: self.max_candidates]
