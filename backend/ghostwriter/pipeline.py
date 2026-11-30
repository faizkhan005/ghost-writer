"""One upload = one pass through components 3 -> 4 -> 5 -> 6 -> 7 -> (8) -> 6 -> 9.

The GPU checker is called at most once per page, with every doubtful word
batched together. A fix re-runs only the decoder for one line.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import intake
from .config import Settings
from .decoder import Decoder, DecoderWeights
from .doubt import Checker, ModalChecker, NullChecker, apply_vote, collect, validate_answer
from .lm import load_lm
from .lookup import CandidateLookup
from .models import Candidate, FixRequest, LineResult, PageResult, ReaderGuess, WordResult
from .reader import GreggVisionReader, Reader, StaticReader


@dataclass
class _Line:
    index: int
    box: intake.LineBox
    guesses: list[list[ReaderGuess]]
    lattice: list[list[Candidate]]
    crops: list[np.ndarray]
    words: list[WordResult]


class GhostWriter:
    def __init__(self, reader: Reader, lookup: CandidateLookup, decoder: Decoder,
                 checker: Checker | None = None):
        self.reader = reader
        self.lookup = lookup
        self.decoder = decoder
        self.checker = checker or NullChecker()

    @classmethod
    def from_settings(cls, s: Settings | None = None, reader: Reader | None = None) -> "GhostWriter":
        s = s or Settings()
        if reader is None:
            reader = (StaticReader([]) if s.reader == "static"
                      else GreggVisionReader(s.reader_model, top_k=s.reader_top_k))
        lookup = CandidateLookup(s.dictionaries, s.uncertainty, s.max_candidates)
        decoder = Decoder(load_lm(s.lm_path), DecoderWeights(s.w_reader, s.w_lm, s.w_checker),
                          beam_size=s.beam_size, doubt_threshold=s.doubt_threshold)
        checker = ModalChecker(s.checker_app) if s.checker == "modal" else NullChecker()
        return cls(reader, lookup, decoder, checker)

    # ------------------------------------------------------------ helpers
    def _attach(self, line: _Line, words: list[WordResult]) -> list[WordResult]:
        for w in words:
            w.bbox = line.box.words[w.index].bbox()
            w.reader_guesses = line.guesses[w.index]
        return words

    # ------------------------------------------------------------ page
    def read_page(self, gray: np.ndarray, use_checker: bool = True) -> PageResult:
        seg = intake.segment(gray)
        boxes = [(li, wb) for li, lb in enumerate(seg.lines) for wb in lb.words]
        crops = [seg.crop(wb) for _, wb in boxes]
        guesses = self.reader.read(crops) if crops else []  # one batch per page

        lines: list[_Line] = []
        k = 0
        for li, lb in enumerate(seg.lines):
            n = len(lb.words)
            g = guesses[k : k + n]
            c = crops[k : k + n]
            k += n
            lattice = [self.lookup.candidates(x) for x in g]
            line = _Line(li, lb, g, lattice, c, [])
            line.words = self._attach(line, self.decoder.decode(lattice))
            lines.append(line)

        notes: list[str] = []
        checker_used = False
        if use_checker and not isinstance(self.checker, NullChecker):
            items = [it for ln in lines for it in collect(ln.index, ln.words, ln.crops)]
            if items:
                answers = self.checker.check(items)
                if all(a is None for a in answers):
                    notes.append("Checker unavailable; showing the decoder's reading.")
                touched: set[int] = set()
                votes: dict[tuple[int, int], str] = {}
                for item, ans in zip(items, answers):
                    idx = validate_answer(ans, len(item.choices))
                    if idx is None:
                        continue
                    ln = lines[item.line]
                    ln.lattice[item.position] = apply_vote(ln.lattice[item.position], idx)
                    votes[(item.line, item.position)] = item.choices[idx]
                    touched.add(item.line)
                for li in touched:  # re-decode those sentences with the votes
                    ln = lines[li]
                    ln.words = self._attach(ln, self.decoder.decode(ln.lattice))
                    for w in ln.words:
                        w.checker_vote = votes.get((li, w.index))
                checker_used = bool(touched)

        result_lines = [LineResult(index=ln.index, bbox=ln.box.bbox(), words=ln.words) for ln in lines]
        return PageResult(
            width=int(seg.image.shape[1]), height=int(seg.image.shape[0]), angle=seg.angle,
            lines=result_lines,
            checker_used=checker_used,
            doubtful_count=sum(w.doubtful for ln in result_lines for w in ln.words),
            notes=notes,
        )

    # ------------------------------------------------------------ fix
    def fix(self, req: FixRequest) -> LineResult:
        lattice = [w.candidates for w in req.words]
        words = self.decoder.decode(lattice, req.pins)
        for w, src in zip(words, req.words):
            w.bbox = src.bbox
            w.reader_guesses = src.reader_guesses
        return LineResult(index=req.line_index, words=words)
