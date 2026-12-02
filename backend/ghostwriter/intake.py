"""Component 3 - Page intake (OpenCV).

Straighten the scan, find the text lines, then group connected strokes into
outlines (one shorthand word each).

Lines are found from the page's rhythm: the line spacing is measured from the
row profile, each line's centre is a peak, and lines are split at the thinnest
row between two centres. (Real book pages have no blank rows between lines:
tall outlines reach into the next line. The first version needed blank rows
and merged a 22-line page from the 1914 Rip Van Winkle into 6 lines.)
Each connected stroke belongs to the line its centre falls in; strokes that
overlap or nearly touch horizontally form one outline. Each word picture keeps
only that outline's own strokes, never a neighbour's tail.

Printed punctuation is not shorthand: periods, quotation marks and the small
"x" used as a question/full stop are dropped before reading, else the reader
turns them into words ("ox", "ellipsis"). Real Gregg brief forms can be almost
as small, so marks are told apart by SHAPE, not size alone: a mark made only of
tick-sized strokes, a pair of side-by-side ticks (quotes), or a small crossed "x".
Dropped marks are listed in ``Segmentation.marks`` and removed from ``ink``.

Spec: .kiro/specs/page-intake
Properties (tests/test_intake_properties.py):
  P-INTAKE-1  every ink pixel lands in exactly one word                (FR-2)
  P-INTAKE-2  re-deskewing an already straight page changes no box     (stable intake)
  P-INTAKE-3  adding punctuation marks next to outlines changes no outline box
"""
from __future__ import annotations

from dataclasses import dataclass, field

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
    id: int = -1  # this word's value in Segmentation.labels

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
    ink: np.ndarray  # boolean ink mask of ``image`` (specks removed)
    angle: float  # degrees we rotated by
    lines: list[LineBox]
    labels: np.ndarray | None = None  # int32 word id per ink pixel, -1 elsewhere
    marks: list[BBox] = field(default_factory=list)  # punctuation dropped from ``ink``

    def crop(self, word: WordBox, pad: int = 4) -> np.ndarray:
        """Word picture for the reader: only this outline's strokes (plus their
        anti-aliased edge), everything else white, with white padding."""
        crop = self.image[word.y : word.y + word.h, word.x : word.x + word.w].copy()
        if self.labels is not None and word.id >= 0:
            own = self.labels[word.y : word.y + word.h, word.x : word.x + word.w] == word.id
            keep = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            crop[~keep] = 255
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


def line_pitch(profile: np.ndarray) -> float | None:
    """Distance between text lines, from the autocorrelation of the row profile."""
    h = len(profile)
    p = profile.astype(np.float64) - profile.mean()
    if not p.any():
        return None
    ac = np.correlate(p, p, "full")[h - 1 :]
    # The autocorrelation always falls away from lag 0; the line spacing is the
    # first real peak after it first drops below zero (not the largest small lag).
    below = np.nonzero(ac[1:] < 0)[0]
    if len(below) == 0:
        return None
    lo, hi = int(below[0]) + 1, max(5, h // 2)
    if hi <= lo + 2:
        return None
    k = int(np.argmax(ac[lo:hi])) + lo
    return float(k) if ac[k] > 0.15 * ac[0] else None


def line_bands(ink: np.ndarray, line_gap: int | None = None) -> list[tuple[int, int]]:
    """Row bands [y0, y1), one per text line.

    Pages with blank rows between lines keep the blank-row bands. Dense pages
    (any band taller than ~1.5 line spacings) are split at the thinnest row
    between consecutive line centres instead.
    """
    blank_row_bands = find_lines(ink, line_gap)
    if len(blank_row_bands) == 0:
        return []
    profile = ink.sum(axis=1).astype(np.float64)
    pitch = line_pitch(profile)
    if pitch is None or max(e - s for s, e in blank_row_bands) <= 1.5 * pitch:
        return blank_row_bands
    k = max(3, int(0.3 * pitch)) | 1
    smooth = np.convolve(profile, np.ones(k) / k, mode="same")
    r, floor = max(1, int(0.4 * pitch)), 0.2 * smooth.max()
    peaks: list[int] = []
    for y in range(len(smooth)):
        if smooth[y] >= floor and smooth[y] == smooth[max(0, y - r) : y + r + 1].max():
            if not peaks or y - peaks[-1] > r:
                peaks.append(y)
    if len(peaks) <= 1:
        return blank_row_bands
    rows = np.nonzero(profile)[0]
    cuts = [int(a + np.argmin(smooth[a:b])) for a, b in zip(peaks, peaks[1:])]
    edges = [int(rows[0])] + cuts + [int(rows[-1]) + 1]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def _is_x_mark(mask: np.ndarray) -> bool:
    """A small hand-set "x": two thin crossing strokes, so there is ink near all
    four corners of its box and in the middle, but the box is mostly empty.
    (A slash reaches two corners, a circle none, a filled blob is not mostly empty.)"""
    h, w = mask.shape
    if h < 5 or w < 5 or not 0.6 <= w / h <= 1.7 or mask.mean() > 0.5:
        return False
    rh, rw = max(1, h // 4), max(1, w // 4)
    corners = (mask[:rh, :rw], mask[:rh, -rw:], mask[-rh:, :rw], mask[-rh:, -rw:])
    middle = mask[h // 2 - rh // 2 : h // 2 + rh // 2 + 1, w // 2 - rw // 2 : w // 2 + rw // 2 + 1]
    return all(c.any() for c in corners) and bool(middle.any())


def _quote_pairs(cands: list[int], stats: np.ndarray, cents: np.ndarray, tick: int) -> set[int]:
    """Opening/closing quotes: two tick-sized strokes side by side at the same height."""
    found: set[int] = set()
    cands = sorted(cands, key=lambda i: cents[i][0])
    for a, b in zip(cands, cands[1:]):
        if a in found:
            continue
        dx, dy = cents[b][0] - cents[a][0], abs(cents[b][1] - cents[a][1])
        if 0 < dx <= 1.8 * tick and dy <= 0.6 * tick:
            found.update((a, b))
    return found


def segment(gray: np.ndarray, deskew: bool = True,
            line_gap: int | None = None, word_gap: int | None = None) -> Segmentation:
    ink = binarize(gray)
    angle = estimate_skew(ink) if deskew else 0.0
    if angle:
        gray = rotate(gray, -angle)
        ink = binarize(gray)
    bands = line_bands(ink, line_gap)
    if not bands:
        return Segmentation(image=gray, ink=ink, angle=angle, lines=[],
                            labels=np.full(ink.shape, -1, np.int32))
    typical = float(np.median([b - a for a, b in bands]))

    # Connected strokes; scanner specks are not ink.
    n, comp, stats, cents = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    min_area = max(3, int(0.0008 * typical * typical))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False

    # Punctuation. A "tick" is the size of a printed dot or quote stroke.
    tick = max(4, int(round(0.1 * typical)))
    w_, h_, a_ = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    tiny = np.maximum(w_, h_) <= tick
    is_mark = np.zeros(n, bool)
    # Quote strokes print a little bigger than dots (Alice 1919: 16-25 px at tick 20).
    strokes = [int(i) for i in np.nonzero(keep & (np.maximum(w_, h_) <= 1.3 * tick))[0]]
    is_mark[list(_quote_pairs(strokes, stats, cents, tick))] = True

    # Each stroke belongs to the line its centre falls in.
    starts = np.array([a for a, _ in bands])
    per_line: list[list[int]] = [[] for _ in bands]
    for i in np.nonzero(keep & ~is_mark)[0]:
        li = int(np.clip(np.searchsorted(starts, cents[i][1], side="right") - 1, 0, len(bands) - 1))
        per_line[li].append(int(i))

    gap = word_gap - 1 if word_gap is not None else max(2, int(0.08 * typical))
    word_of = np.full(n, -1, np.int32)
    lines: list[LineBox] = []
    next_id = 0
    for (y0, y1), comps in zip(bands, per_line):
        if not comps:
            continue
        comps.sort(key=lambda i: (stats[i][cv2.CC_STAT_LEFT], stats[i][cv2.CC_STAT_TOP]))
        groups: list[list[int]] = []
        right = -10**9
        for i in comps:
            x0 = stats[i][cv2.CC_STAT_LEFT]
            x1 = x0 + stats[i][cv2.CC_STAT_WIDTH]
            if groups and x0 <= right + gap:  # overlapping or nearly touching: same outline
                groups[-1].append(i)
                right = max(right, x1)
            else:
                groups.append([i])
                right = x1
        words = []
        for g in groups:
            if all(tiny[i] for i in g):  # periods, colons, commas: only tick-sized strokes
                is_mark[g] = True
                continue
            if len(g) == 1 and max(w_[g[0]], h_[g[0]]) <= 2.5 * tick:
                i = g[0]
                x, y = stats[i][cv2.CC_STAT_LEFT], stats[i][cv2.CC_STAT_TOP]
                if _is_x_mark(comp[y : y + h_[i], x : x + w_[i]] == i):
                    is_mark[i] = True
                    continue
            xs0 = min(stats[i][cv2.CC_STAT_LEFT] for i in g)
            ys0 = min(stats[i][cv2.CC_STAT_TOP] for i in g)
            xs1 = max(stats[i][cv2.CC_STAT_LEFT] + stats[i][cv2.CC_STAT_WIDTH] for i in g)
            ys1 = max(stats[i][cv2.CC_STAT_TOP] + stats[i][cv2.CC_STAT_HEIGHT] for i in g)
            word_of[g] = next_id
            words.append(WordBox(x=int(xs0), y=int(ys0), w=int(xs1 - xs0), h=int(ys1 - ys0), id=next_id))
            next_id += 1
        if words:
            lines.append(LineBox(y=y0, h=y1 - y0, words=tuple(words)))
    marks = [BBox(x=int(stats[i][cv2.CC_STAT_LEFT]), y=int(stats[i][cv2.CC_STAT_TOP]),
                  w=int(w_[i]), h=int(h_[i])) for i in np.nonzero(is_mark)[0]]
    ink = keep[comp] & ~is_mark[comp] & ink
    labels = np.where(ink, word_of[comp], -1).astype(np.int32)
    return Segmentation(image=gray, ink=ink, angle=angle, lines=lines, labels=labels, marks=marks)
