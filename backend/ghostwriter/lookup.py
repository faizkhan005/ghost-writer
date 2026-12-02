"""Component 5 - Candidate lookup (Grascii Search, MIT).

Turns each reader guess (a Grascii spelling) into the English words it could
be. Example: "RAT" -> Rate, Writ, Ride, Late ...

Score of one candidate = log(reader prob) - LOOKUP_PENALTY * edit distance
between the guessed spelling and the dictionary spelling. An exact dictionary
match costs nothing; fuzzier matches found at uncertainty 1-2 cost more.

The 1916 dictionary has two gaps, both filled from the 1916 system itself:
- Brief forms: the commonest words (was, and, in, a ...) are taught in the manual,
  not listed in the dictionary. `data/brief_forms_1916.tsv` holds them, derived
  from the 1924 phrase book (scripts/build_brief_forms.py).
- Endings: the dictionary lists base words only (22 plural pairs in 15,832 words).
  Its own pairs show plural = +S, past = +D or +T, -ing = +' (the -ing dot), so a
  spelling with one of those endings also looks up its base and offers the
  inflected word, at INFLECTION_PENALTY extra.

Spec: .kiro/specs/candidate-lookup
Properties (tests/test_lookup_properties.py):
  P-LOOKUP-1  round trip: searching any dictionary entry's Grascii returns that word (FR-4)
  P-LOOKUP-2  same input twice -> same candidates (deterministic)
  P-LOOKUP-3  at most max_candidates, sorted by score, no duplicate words
  P-LOOKUP-4  round trip for every brief form and for base+ending spellings
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from .models import Candidate, ReaderGuess

LOOKUP_PENALTY = 0.5
INFLECTION_PENALTY = 0.25
BRIEF_FORMS_FILE = Path(__file__).resolve().parent / "data" / "brief_forms_1916.tsv"
# Endings as the 1916 dictionary writes them (measured on its own base/inflected pairs).
ENDINGS = (("S", "s"), ("D", "ed"), ("T", "ed"), ("'", "ing"))
VOWELS = set("aeiou")
# Closed-class words take no endings ("of" -> "ofs", "in" -> "ined" came out of the
# hosted app before this list). Also used by scripts/build_brief_forms.py.
FUNCTION_WORDS = frozenset("""
a an the i me my we us our you your yours he him his she her it its they them their
be been being is am are was were has have had having do does did done
in on at by as of to for from with into onto upon about before after ago than
and or but nor so that what which who whom whose when where why how
no not any some each every all both this these those per because either neither
off out up down over under very too also only just then there here
""".split())
# Endings where English does not double the last consonant (offered, opened, ...).
NO_DOUBLING = ("er", "en", "on", "el", "al", "or", "an", "om", "et", "ow")


def load_brief_forms(path: Path = BRIEF_FORMS_FILE) -> list[tuple[str, str]]:
    """(grascii, word) pairs from the brief-form file; [] if it is missing."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            out.append((parts[0].strip().upper(), parts[1].strip()))
    return out


def inflections(word: str, ending: str) -> list[str]:
    """inflect(), plus the doubled-consonant spelling for longer words ending
    consonant-vowel-consonant, where English depends on stress (begin -> beginning,
    visit -> visiting): both are offered and the decoder's context decides."""
    main = inflect(word, ending)
    if not main:
        return []
    w = word.lower()
    if (ending in ("ed", "ing") and len(w) > 4 and w[-1] not in VOWELS | set("wxy")
            and w[-2] in VOWELS and w[-3] not in VOWELS and not w.endswith(NO_DOUBLING)):
        return [main, w + w[-1] + ending]
    return [main]


def inflect(word: str, ending: str) -> str | None:
    """Regular English spelling of word + ending ("s", "ed", "ing"); None for phrases."""
    w = word.lower()
    if not w.isalpha() or len(w) < 3 or w in FUNCTION_WORDS:
        return None
    # stop -> stopped, but open -> opened: double only short words starting with a consonant
    cvc = (len(w) <= 4 and w[0] not in VOWELS and w[-1] not in VOWELS | set("wxy")
           and w[-2] in VOWELS and w[-3:-2] not in VOWELS)
    if ending == "s":
        if w.endswith(("s", "x", "z", "ch", "sh")):
            return w + "es"
        return w[:-1] + "ies" if w[-1] == "y" and w[-2] not in VOWELS else w + "s"
    if ending == "ed":
        if w.endswith("e"):
            return w + "d"
        if w[-1] == "y" and w[-2] not in VOWELS:
            return w[:-1] + "ied"
        return w + w[-1] + "ed" if cvc else w + "ed"
    if ending == "ing":
        if w.endswith("ie"):
            return w[:-2] + "ying"
        if w.endswith("e") and not w.endswith(("ee", "ye", "oe")):
            return w[:-1] + "ing"
        return w + w[-1] + "ing" if cvc else w + "ing"
    return None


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
        self.brief_forms = load_brief_forms()
        for g, w in self.brief_forms:
            if w not in self._exact.setdefault(g, []):
                self._exact[g].append(w)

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
        # Brief forms match exactly only: they are one or two strokes long, so "one
        # stroke off" would put them in nearly every list (measured: WER rose on
        # both book pages when they matched at edit distance 1).
        return tuple(seen)

    def search(self, grascii: str, uncertainty: int | None = None) -> list[tuple[str, str]]:
        """(dictionary grascii, english) pairs for one spelling."""
        u = self.uncertainty if uncertainty is None else uncertainty
        return list(self._search(grascii.strip().upper(), u))

    def reverse(self, word: str) -> list[str]:
        """Grascii spellings of an English word (used by the MCP server and tests)."""
        return [r.entry.grascii for r in (self._reverse.sorted_search(reverse=word) or [])]

    # ------------------------------------------------------------ candidates
    def _matches(self, grascii: str) -> list[tuple[str, str, float]]:
        """(dictionary grascii, english, penalty) for one spelling, with endings."""
        g = grascii.strip().upper()
        out = [(dg, t, LOOKUP_PENALTY * edit_distance(g, dg.upper())) for dg, t in self.search(g)]
        for mark, ending in ENDINGS:
            stem = g[: -len(mark)]
            if not g.endswith(mark) or len(stem) < 1:
                continue
            for dg, t in self.search(stem):
                pen = LOOKUP_PENALTY * edit_distance(stem, dg.upper()) + INFLECTION_PENALTY
                for word in inflections(t, ending):
                    out.append((dg + mark, word, pen))
        return out

    def candidates(self, guesses: Iterable[ReaderGuess]) -> list[Candidate]:
        best: dict[str, Candidate] = {}
        for guess in guesses:
            if guess.prob <= 0:
                continue
            log_p = math.log(guess.prob)
            for dict_grascii, translation, penalty in self._matches(guess.grascii):
                word = normalize_word(translation)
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
