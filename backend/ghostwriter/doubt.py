"""Component 7 - Doubt gate, and component 8's client side (the checker).

The gate collects every word whose best reading barely beats the next one.
All doubtful words on a page go to the checker in ONE call. The checker sees
the word picture, the sentence around it and a numbered list of up to 10
candidates, and may only answer with a number from that list.

Spec: .kiro/specs/doubt-checker
Properties (tests/test_doubt_properties.py):
  P-CHK-1  checker cannot invent: any answer outside 1..len(candidates) is ignored
  P-CHK-2  a vote only ever goes to an existing candidate
  P-CHK-3  checker failure never fails the page (it turns itself off)
"""
from __future__ import annotations

import base64
import logging
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import cv2
import numpy as np

from .models import Candidate, WordResult

log = logging.getLogger(__name__)
MAX_CHOICES = 10
CHECKER_VOTE = 1.0


@dataclass
class CheckItem:
    line: int
    position: int
    crop_png_b64: str
    sentence: str  # decoded line with the doubtful word replaced by "____"
    choices: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def is_doubtful(margin: float, threshold: float) -> bool:
    return margin < threshold


def encode_crop(crop: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", crop)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def collect(line_index: int, words: list[WordResult], crops: Sequence[np.ndarray | None]) -> list[CheckItem]:
    items = []
    for w in words:
        if not w.doubtful or w.pinned or len(w.candidates) < 2:
            continue  # nothing to choose between
        sentence = " ".join("____" if o.index == w.index else o.word for o in words)
        crop = crops[w.index] if w.index < len(crops) else None
        items.append(CheckItem(
            line=line_index, position=w.index,
            crop_png_b64=encode_crop(crop) if crop is not None else "",
            sentence=sentence,
            choices=[c.word for c in w.candidates[:MAX_CHOICES]],
        ))
    return items


def validate_answer(answer: object, n_choices: int) -> int | None:
    """Return a 0-based index, or None if the answer is not a number in 1..n."""
    if isinstance(answer, bool):
        return None
    try:
        k = int(str(answer).strip())
    except (TypeError, ValueError):
        return None
    return k - 1 if 1 <= k <= n_choices else None


def apply_vote(candidates: list[Candidate], index: int | None) -> list[Candidate]:
    """Copy of the candidate list with the checker's pick given a bonus."""
    out = [c.model_copy() for c in candidates]
    if index is not None and 0 <= index < min(len(out), MAX_CHOICES):
        out[index].checker_bonus = CHECKER_VOTE
        out[index].sources = out[index].sources + ["checker"]
    return out


class Checker(Protocol):
    def check(self, items: list[CheckItem]) -> list[object]: ...


class NullChecker:
    """Option A behaviour: no GPU, no votes."""

    def check(self, items: list[CheckItem]) -> list[object]:
        return [None] * len(items)


class ModalChecker:
    """Calls the Qwen3-VL-2B checker deployed by checker_service/app.py."""

    def __init__(self, app_name: str = "ghost-writer-checker"):
        self.app_name = app_name

    def check(self, items: list[CheckItem]) -> list[object]:
        if not items:
            return []
        try:
            import modal

            cls = modal.Cls.from_name(self.app_name, "Checker")
            return list(cls().check.remote([i.to_dict() for i in items]))
        except Exception as exc:  # checker turns itself off; the page still reads
            log.warning("checker unavailable, continuing without it: %s", exc)
            return [None] * len(items)
