"""Component 9 - Result builder types.

Every word the API returns carries its score, its margin over the runner-up,
whether it was flagged as doubtful, and the full list of alternatives, so the
review screen can shade it honestly and offer fixes.
Spec: .kiro/specs/context-decoder, .kiro/specs/review-screen
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class ReaderGuess(BaseModel):
    """One Grascii spelling proposed by the word reader (component 4)."""

    grascii: str
    prob: float = Field(ge=0.0, le=1.0)


class Candidate(BaseModel):
    """One English word that this outline could be (component 5).

    ``base_score`` is the log-score from reader + lookup alone; the decoder adds
    the language model and, for doubtful words, the checker's vote.
    """

    word: str
    grascii: str
    reader_prob: float
    lookup_penalty: float = 0.0
    base_score: float
    checker_bonus: float = 0.0
    sources: list[str] = Field(default_factory=list)  # e.g. ["reader:RAT", "lookup:u1"]


class Alternative(BaseModel):
    word: str
    sentence_score: float
    prob: float
    sources: list[str] = Field(default_factory=list)


class WordResult(BaseModel):
    index: int
    bbox: BBox | None = None
    word: str
    confidence: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0)
    doubtful: bool
    pinned: bool = False
    checker_vote: str | None = None
    reader_guesses: list[ReaderGuess] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)


class LineResult(BaseModel):
    index: int
    bbox: BBox | None = None
    words: list[WordResult]

    @property
    def text(self) -> str:
        return " ".join(w.word for w in self.words)


class PageResult(BaseModel):
    width: int
    height: int
    angle: float = 0.0  # degrees intake straightened by; boxes are in the straightened frame
    lines: list[LineResult]
    checker_used: bool = False
    doubtful_count: int = 0
    notes: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


class FixWord(BaseModel):
    """What the browser sends back for one word when the user fixes a line.

    The fix endpoint is stateless: the client returns the candidate lattice it
    received, so any API container can re-decode the line.
    """

    candidates: list[Candidate]
    bbox: BBox | None = None
    reader_guesses: list[ReaderGuess] = Field(default_factory=list)


class FixRequest(BaseModel):
    line_index: int = 0
    words: list[FixWord]
    pins: dict[int, str] = Field(default_factory=dict)
