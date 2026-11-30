"""Component 3 - Page intake (OpenCV).

Straighten the scan, find lines by row projection, then cut each line into
words at the wide gaps printed Gregg leaves between outlines.

Spec: .kiro/specs/page-intake
Properties (tests/test_intake_properties.py):
  P-INTAKE-1  every ink pixel lands in exactly one word box        (FR-2)
  P-INTAKE-2  re-deskewing an already straight page changes no box (stable intake)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import BBox

MAX_SKEW_DEG = 5.0
SKEW_STEP_DEG = 0.25
# Below this angle we do not rotate at all. This is what makes intake stable.
MIN_SKEW_DEG = 0.5
# ...and only when the best angle makes the row profile this much sharper.
MIN_GAIN = 1.10
# ...and only when there is enough text to judge (a real page has dozens of outlines).
MIN_MARKS_FOR_SKEW = 12


@dataclass(frozen=True)
class WordBox:
    x: int
    y: int
    w: int
    h: int

    def bbox(self) -> BBox:
        return BBox(x=self.x, y=self.y, w=self.w, h=self.h)


@dataclass(frozen=True)
class LineBox:
    y: int
    h: int
    words: tuple[WordBox, ...]

    def bbox(self) -> BBox:
        if not self.words:
            return BBox(x=0, y=self.y, w=0, h=self.h)
        x0 = min(w.x for w in self.words)
        x1 = max(w.x + w.w for w in self.words)
        return BBox(x=x0, y=self.y, w=x1 - x0, h=self.h)


@dataclass
class Segmentation:
    image: np.ndarray  # deskewed grayscale page, uint8
    ink: np.ndarray  # boolean ink mask of ``image``
    angle: float  # degrees we rotated by
    lines: list[LineBox]

    def crop(self, word: WordBox, pad: int = 4) -> np.ndarray:
        """Word picture for the reader: grayscale, white padding around the ink."""
        crop = self.image[word.y : word.y + word.h, word.x : word.x + word.w]
        return cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


# ---------------------------------------------------------------- loading

def load_gray(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode the image. Upload a PNG or JPEG.")
    return img


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink mask (True = ink). Otsu on a lightly blurred page; ink is dark."""
    if gray.min() == gray.max():
        return np.zeros(gray.shape, dtype=bool)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask > 0


# ---------------------------------------------------------------- deskew

def _row_profile_score(ys: np.ndarray, xs: np.ndarray, angle_deg: float, height: int) -> float:
    a = np.deg2rad(angle_deg)
    yr = np.round(ys * np.cos(a) - xs * np.sin(a)).astype(np.int64)
    yr -= yr.min()
    hist = np.bincount(yr, minlength=height)
    return float(np.sum(hist.astype(np.float64) ** 2))


def estimate_skew(ink: np.ndarray) -> float:
    """Tilt of the text in degrees, in ``rotate``'s convention: a page made with
    ``rotate(page, a)`` measures as ``a``, and ``rotate(img, -a)`` straightens it.
    0.0 if the page is already straight."""
    ys, xs = np.nonzero(ink)
    if len(ys) < 20:
        return 0.0
    # Too few marks to judge tilt: two blobs on one line can always be "aligned"
    # by some rotation. Found by the stable-intake property test.
    n_marks = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
    if n_marks < MIN_MARKS_FOR_SKEW:
        return 0.0
    if len(ys) > 200_000:  # subsample big scans, deterministically
        idx = np.linspace(0, len(ys) - 1, 200_000).astype(np.int64)
        ys, xs = ys[idx], xs[idx]
    angles = np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 1e-9, SKEW_STEP_DEG)
    scores = [_row_profile_score(ys, xs, a, ink.shape[0]) for a in angles]
    best = float(angles[int(np.argmax(scores))])
    zero_score = _row_profile_score(ys, xs, 0.0, ink.shape[0])
    # Only rotate when rows get clearly sharper; otherwise "leave it alone".
    # A loose test here let sparse straight pages drift by ~0.75 deg (found by
    # the stable-intake property test).
    if abs(best) < MIN_SKEW_DEG or max(scores) < MIN_GAIN * zero_score:
        return 0.0
    return best


def rotate(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    if angle_deg == 0.0:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle_deg, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


# ---------------------------------------------------------------- cutting

def _runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True values."""
    padded = np.concatenate([[False], mask_1d.astype(bool), [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def _merge_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def find_lines(ink: np.ndarray, line_gap: int | None = None) -> list[tuple[int, int]]:
    """Row bands [y0, y1) that contain ink. Small gaps (vowel marks above or
    below an outline) are merged into the band."""
    runs = _runs(ink.any(axis=1))
    if not runs:
        return []
    if line_gap is None:
        heights = sorted(e - s for s, e in runs)
        line_gap = max(1, int(0.25 * heights[len(heights) // 2]))
    return _merge_runs(runs, line_gap)


def cut_words(ink_band: np.ndarray, word_gap: int | None = None) -> list[tuple[int, int]]:
    """Column ranges [x0, x1) of each outline inside one line band.

    Gaps narrower than ``word_gap`` are inside an outline (disjoined strokes);
    wider gaps separate outlines. Default: 35% of the band height.
    """
    runs = _runs(ink_band.any(axis=0))
    if not runs:
        return []
    if word_gap is None:
        word_gap = max(3, int(0.35 * ink_band.shape[0]))
    return _merge_runs(runs, word_gap - 1)


def segment(gray: np.ndarray, deskew: bool = True,
            line_gap: int | None = None, word_gap: int | None = None) -> Segmentation:
    ink = binarize(gray)
    angle = estimate_skew(ink) if deskew else 0.0
    if angle:
        gray = rotate(gray, -angle)
        ink = binarize(gray)
    lines: list[LineBox] = []
    for y0, y1 in find_lines(ink, line_gap):
        band = ink[y0:y1]
        words = []
        for x0, x1 in cut_words(band, word_gap):
            rows = np.nonzero(band[:, x0:x1].any(axis=1))[0]
            wy0, wy1 = int(rows[0]) + y0, int(rows[-1]) + 1 + y0
            words.append(WordBox(x=x0, y=wy0, w=x1 - x0, h=wy1 - wy0))
        lines.append(LineBox(y=y0, h=y1 - y0, words=tuple(words)))
    return Segmentation(image=gray, ink=ink, angle=angle, lines=lines)
