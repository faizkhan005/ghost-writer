"""Component 6b - Context decoder (beam search over the word lattice).

Each path's score =  w_reader  * sum(candidate base_score)      reader + lookup
                   + w_checker * sum(candidate checker_bonus)   Option C vote
                   + w_lm      * log P(sentence)                 language model

After the beam search, a local pass swaps one word at a time until no single
swap improves the sentence. Then, for every position, the margin is the
score of the best sentence minus the score of the best sentence that uses a
different word there. Confidence is a fixed increasing function of that margin,
so a smaller margin can never look more certain (honest shading).

Spec: .kiro/specs/context-decoder
Properties (tests/test_decoder_properties.py):
  P-DEC-1  closed output: every word comes from that position's candidates (or is UNKNOWN)
  P-DEC-2  pinned stays pinned across any re-decode                        (FR-8)
  P-DEC-3  honest shading: smaller margin -> confidence no higher          (QR-3)
  P-DEC-4  below-threshold margin -> doubtful = True                       (QR-3)
  P-DEC-5  deterministic
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .lm import LanguageModel, score_words
from .models import Alternative, Candidate, WordResult

UNKNOWN = "[?]"
MAX_MARGIN = 10.0
UNKNOWN_SCORE = -12.0


def confidence_from_margin(margin: float) -> float:
    """0.5 at a dead heat, approaching 1 as the margin grows. Strictly increasing."""
    return 1.0 - 0.5 * math.exp(-max(0.0, margin))


@dataclass
class DecoderWeights:
    reader: float = 1.0
    lm: float = 1.0
    checker: float = 2.0


def _options(cands: list[Candidate], pin: str | None) -> list[Candidate]:
    if pin is not None:
        for c in cands:
            if c.word == pin:
                return [c]
        return [Candidate(word=pin, grascii="", reader_prob=0.0, base_score=0.0, sources=["user-fix"])]
    if not cands:
        return [Candidate(word=UNKNOWN, grascii="", reader_prob=0.0, base_score=UNKNOWN_SCORE,
                          sources=["no-candidates"])]
    return cands


class Decoder:
    def __init__(self, lm: LanguageModel, weights: DecoderWeights | None = None,
                 beam_size: int = 8, doubt_threshold: float = 1.0):
        self.lm = lm
        self.w = weights or DecoderWeights()
        self.beam_size = beam_size
        self.doubt_threshold = doubt_threshold

    # ------------------------------------------------------------ scoring
    def _local(self, c: Candidate) -> float:
        return self.w.reader * c.base_score + self.w.checker * c.checker_bonus

    def sentence_score(self, path: list[Candidate]) -> float:
        state = self.lm.begin()
        total = 0.0
        for c in path:
            lp, state = score_words(self.lm, state, c.word)
            total += self._local(c) + self.w.lm * lp
        return total + self.w.lm * self.lm.end(state)

    # ------------------------------------------------------------ search
    def _beam(self, lattice: list[list[Candidate]]) -> list[int]:
        beams: list[tuple[float, object, list[int]]] = [(0.0, self.lm.begin(), [])]
        for opts in lattice:
            grown = []
            for score, state, idx in beams:
                for j, c in enumerate(opts):
                    lp, st = score_words(self.lm, state, c.word)
                    grown.append((score + self._local(c) + self.w.lm * lp, st, idx + [j]))
            grown.sort(key=lambda b: (-b[0], b[2]))
            beams = grown[: self.beam_size]
        finished = [(s + self.w.lm * self.lm.end(st), idx) for s, st, idx in beams]
        finished.sort(key=lambda b: (-b[0], b[1]))
        return finished[0][1]

    def _improve(self, lattice: list[list[Candidate]], idx: list[int]) -> list[int]:
        """Coordinate ascent: no single-word swap may beat the returned path."""
        best = self.sentence_score([lattice[i][j] for i, j in enumerate(idx)])
        for _ in range(len(idx) * 4):
            changed = False
            for i, opts in enumerate(lattice):
                for j in range(len(opts)):
                    if j == idx[i]:
                        continue
                    trial = idx.copy()
                    trial[i] = j
                    s = self.sentence_score([lattice[k][m] for k, m in enumerate(trial)])
                    if s > best + 1e-9:
                        best, idx, changed = s, trial, True
            if not changed:
                break
        return idx

    # ------------------------------------------------------------ public
    def decode(self, line: list[list[Candidate]], pins: dict[int, str] | None = None) -> list[WordResult]:
        pins = pins or {}
        lattice = [_options(c, pins.get(i)) for i, c in enumerate(line)]
        if not lattice:
            return []
        idx = self._improve(lattice, self._beam(lattice))
        best_path = [lattice[i][j] for i, j in enumerate(idx)]
        best_score = self.sentence_score(best_path)

        results: list[WordResult] = []
        for i, opts in enumerate(lattice):
            chosen = best_path[i]
            scored = []
            for c in opts:
                path = best_path.copy()
                path[i] = c
                scored.append((best_score if c is chosen else self.sentence_score(path), c))
            scored.sort(key=lambda t: (-t[0], t[1].word))
            m = max(s for s, _ in scored)
            z = sum(math.exp(s - m) for s, _ in scored)
            alts = [Alternative(word=c.word, sentence_score=round(s, 4),
                                prob=math.exp(s - m) / z, sources=c.sources) for s, c in scored]
            pinned = i in pins
            others = [s for s, c in scored if c is not chosen]
            if pinned:
                margin, conf, doubtful = MAX_MARGIN, 1.0, False
            elif chosen.word == UNKNOWN:
                margin, conf, doubtful = 0.0, 0.0, True
            else:
                margin = min(MAX_MARGIN, best_score - max(others)) if others else MAX_MARGIN
                margin = max(0.0, margin)
                conf = confidence_from_margin(margin)
                doubtful = margin < self.doubt_threshold
            results.append(WordResult(
                index=i, word=chosen.word, confidence=conf, margin=margin, doubtful=doubtful,
                pinned=pinned, candidates=line[i], alternatives=alts,
            ))
        return results
