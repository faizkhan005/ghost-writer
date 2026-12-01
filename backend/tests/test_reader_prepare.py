"""Spec: .kiro/specs/recognizer-eval (requirement 1.4). Crop preparation makes every
word picture look like the reader's training images (margin, soft edges)."""
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.reader import MARGIN_X, MARGIN_Y, prepare


@st.composite
def outline_crops(draw):
    """A dark blob (at least 12 px, like a real printed outline) somewhere inside a
    white frame, bitonal or anti-aliased. Below ~12 px a 1-px margin is already a
    large fraction, so relative margins cannot match there."""
    h, w = draw(st.integers(20, 120)), draw(st.integers(20, 200))
    img = np.full((h, w), 255, np.uint8)
    y0, x0 = draw(st.integers(0, h - 12)), draw(st.integers(0, w - 12))
    y1, x1 = draw(st.integers(y0 + 12, h)), draw(st.integers(x0 + 12, w))
    img[y0:y1, x0:x1] = 0
    if draw(st.booleans()):  # anti-aliased like the training images
        img[max(0, y0 - 1), x0:x1] = 128
    return img


def _ink_box(a):
    ys, xs = np.nonzero(a < 128)
    return ys.min(), ys.max(), xs.min(), xs.max()


@pytest.mark.property
@given(outline_crops())
def test_prepare_gives_training_margins(crop):
    """P-READER-2: WHEN a word picture is prepared THE SYSTEM SHALL surround the ink
    with the training images' relative margin, whatever the input framing."""
    out = prepare(crop)
    y0, y1, x0, x1 = _ink_box(out)
    h, w = out.shape
    assert x0 >= 1 and y0 >= 1 and x1 <= w - 2 and y1 <= h - 2
    ink_w, ink_h = (x1 - x0 + 1) / w, (y1 - y0 + 1) / h
    assert abs(ink_w - (1 - 2 * MARGIN_X)) < 0.1
    assert abs(ink_h - (1 - 2 * MARGIN_Y)) < 0.15


def test_bitonal_is_softened_and_greyscale_is_not():
    bitonal = np.full((40, 60), 255, np.uint8)
    bitonal[10:30, 10:50] = 0
    assert len(np.unique(prepare(bitonal))) > 3  # edges softened
    soft = bitonal.copy()
    soft[9, 10:50] = 100
    soft[30, 10:50] = 180
    out = prepare(soft)
    assert set(np.unique(out)) <= {0, 100, 180, 255}  # left as is (only re-framed)


def test_blank_picture_does_not_crash():
    assert prepare(np.full((10, 10), 255, np.uint8)).shape[0] >= 10
