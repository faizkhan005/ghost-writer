"""Spec: .kiro/specs/page-intake  (requirements 1.x, 2.x)"""
import cv2
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter import intake


@st.composite
def straight_pages(draw, max_offset=4):
    """Random printed-looking pages: rows of ink blobs sitting near a shared
    baseline (like printed text), wide gaps between words and lines, never
    rotated. ``max_offset`` is how far a blob may sit off the baseline."""
    n_lines = draw(st.integers(1, 4))
    page = np.full((60 + 70 * n_lines, 600), 255, np.uint8)
    y = 30
    for _ in range(n_lines):
        x = 20
        for _ in range(draw(st.integers(1, 6))):
            w = draw(st.integers(8, 60))
            h = draw(st.integers(6, 30))
            dy = draw(st.integers(0, min(max_offset, 30 - h)))
            if x + w >= 580:
                break
            cv2.rectangle(page, (x, y + dy), (x + w - 1, y + dy + h - 1), 0, -1)
            x += w + draw(st.integers(25, 50))
        y += 70
    return page


@pytest.mark.property
@given(straight_pages())
def test_every_ink_pixel_in_exactly_one_box(page):
    """P-INTAKE-1 / FR-2: WHEN a page is segmented THE SYSTEM SHALL assign every
    ink pixel to exactly one outline box."""
    seg = intake.segment(page)
    cover = np.zeros(seg.ink.shape, np.int32)
    for line in seg.lines:
        for w in line.words:
            cover[w.y : w.y + w.h, w.x : w.x + w.w] += 1
    assert np.all(cover[seg.ink] == 1)


@pytest.mark.property
@given(straight_pages())
def test_stable_intake(page):
    """P-INTAKE-2: WHEN a page that is already straight is deskewed again THE
    SYSTEM SHALL leave the word boxes unchanged."""
    first = intake.segment(page)
    second = intake.segment(first.image)
    assert first.angle == 0.0 and second.angle == 0.0
    assert first.lines == second.lines


@pytest.mark.property
@given(straight_pages(max_offset=24))
def test_intake_is_idempotent(page):
    """P-INTAKE-2 (general form): for ANY page, running intake on intake's own
    output changes nothing, so a re-read never moves a box."""
    first = intake.segment(page)
    second = intake.segment(first.image)
    assert second.angle == 0.0
    assert first.lines == second.lines


@st.composite
def pages_with_punctuation(draw):
    """(clean page, same page with printed punctuation in the gaps between outlines)."""
    n_lines = draw(st.integers(1, 3))
    clean = np.full((60 + 70 * n_lines, 600), 255, np.uint8)
    y = 30
    gaps = []
    for _ in range(n_lines):
        x = 20
        for _ in range(draw(st.integers(2, 6))):
            w, h = draw(st.integers(10, 60)), draw(st.integers(14, 30))
            gap = draw(st.integers(30, 50))
            if x + w + gap >= 580:
                break
            cv2.rectangle(clean, (x, y), (x + w - 1, y + h - 1), 0, -1)
            gaps.append((x + w + gap // 2, y + 8))
            x += w + gap
        y += 70
    marked = clean.copy()
    for cx, cy in gaps[:-1]:
        kind = draw(st.sampled_from(["dot", "quotes", "none"]))
        if kind == "dot":
            cv2.rectangle(marked, (cx - 1, cy - 1), (cx + 1, cy + 1), 0, -1)
        elif kind == "quotes":
            cv2.rectangle(marked, (cx - 3, cy - 2), (cx - 2, cy + 1), 0, -1)
            cv2.rectangle(marked, (cx + 1, cy - 2), (cx + 2, cy + 1), 0, -1)
    return clean, marked


@pytest.mark.property
@given(pages_with_punctuation())
def test_punctuation_changes_no_outline(pages):
    """P-INTAKE-3 / FR-2: WHEN printed punctuation (dots, quotation marks) sits
    between outlines THE SYSTEM SHALL drop it and leave every outline box as it
    is on the same page without punctuation."""
    clean, marked = pages
    a, b = intake.segment(clean), intake.segment(marked)
    assert [w for line in a.lines for w in line.words] == [w for line in b.lines for w in line.words]
    assert not a.marks
    assert not np.any(b.ink & (clean > 127))  # nothing of the punctuation is left as ink


def test_real_page_drops_only_punctuation():
    """Alice (1919) p.3 left column: 4 quotation marks, a period and an "x" are
    dropped; the 49 outlines, including the tiny brief forms "so she was", stay."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[2] / "data" / "test_pages" / "alice-1919-p3-left" / "page.png"
    if not page.exists():
        pytest.skip("test page not present")
    seg = intake.segment(intake.load_gray(page.read_bytes()))
    assert sum(len(line.words) for line in seg.lines) == 49
    assert len(seg.marks) == 10
    assert [len(w) for w in [seg.lines[-1].words]] == [6]


def test_detects_real_skew():
    page = np.full((400, 800), 255, np.uint8)
    for row in range(5):
        for col in range(8):
            cv2.rectangle(page, (40 + col * 90, 40 + row * 70), (100 + col * 90, 60 + row * 70), 0, -1)
    tilted = intake.rotate(page, 3.0)
    assert abs(intake.estimate_skew(intake.binarize(tilted)) - 3.0) <= 0.5
    seg = intake.segment(tilted)
    assert seg.angle != 0.0
    assert intake.estimate_skew(intake.binarize(seg.image)) == 0.0  # straight afterwards
    assert len(seg.lines) == 5 and all(len(line.words) == 8 for line in seg.lines)


def test_blank_page_has_no_lines():
    assert intake.segment(np.full((100, 100), 255, np.uint8)).lines == []
