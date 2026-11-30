"""Spec: .kiro/specs/context-decoder"""
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.decoder import UNKNOWN, Decoder, confidence_from_margin
from ghostwriter.models import Candidate

VOCAB = ["please", "write", "right", "rate", "to", "you", "your", "soon", "seen", "the",
         "letter", "later", "of", "first", "glad", "hear", "here", "from", "send"]

cand = st.builds(
    lambda w, s: Candidate(word=w, grascii="", reader_prob=0.5, base_score=s),
    st.sampled_from(VOCAB), st.floats(-6.0, 0.0),
)


def _dedupe(cs):
    seen, out = set(), []
    for c in cs:
        if c.word not in seen:
            seen.add(c.word)
            out.append(c)
    return out


lattices = st.lists(st.lists(cand, min_size=0, max_size=5).map(_dedupe), min_size=1, max_size=6)


@st.composite
def lattice_and_pins(draw):
    lat = draw(lattices)
    pins = draw(st.dictionaries(st.integers(0, len(lat) - 1),
                                st.sampled_from(VOCAB + ["zebra"]), max_size=len(lat)))
    return lat, pins


@pytest.fixture(scope="module")
def decoder(lm):
    return Decoder(lm, beam_size=6, doubt_threshold=1.0)


@pytest.mark.property
@given(lattices)
def test_closed_output(decoder, lat):
    """P-DEC-1: THE SYSTEM SHALL output only words that appear in that
    position's candidate list (or mark the word as unknown)."""
    for w, cands in zip(decoder.decode(lat), lat):
        assert w.word in {c.word for c in cands} or (not cands and w.word == UNKNOWN)


@pytest.mark.property
@given(lattice_and_pins())
def test_pinned_stays_pinned(decoder, lp):
    """P-DEC-2 / FR-8: WHEN a user pins a correction and decoding reruns THE
    SYSTEM SHALL keep the pinned word."""
    lat, pins = lp
    first = decoder.decode(lat, pins)
    again = decoder.decode([w.candidates for w in first], pins)
    for out in (first, again):
        for i, word in pins.items():
            assert out[i].word == word and out[i].pinned


@pytest.mark.property
@given(lattices)
def test_honest_shading(decoder, lat):
    """P-DEC-3 / QR-3: WHEN one word's score margin is smaller than another's
    THE SYSTEM SHALL shade it at least as doubtful."""
    words = [w for w in decoder.decode(lat) if not w.pinned and w.word != UNKNOWN]
    for a in words:
        for b in words:
            if a.margin < b.margin:
                assert a.confidence <= b.confidence


@pytest.mark.property
@given(lattices)
def test_low_margin_is_flagged(decoder, lat):
    """P-DEC-4 / QR-3: every word below the threshold is visibly marked."""
    for w in decoder.decode(lat):
        if not w.pinned:
            assert w.doubtful == (w.margin < decoder.doubt_threshold or w.word == UNKNOWN)


@pytest.mark.property
@given(lattices)
def test_no_single_swap_beats_output(decoder, lat):
    """The returned sentence is at least as good as any one-word change."""
    out = decoder.decode(lat)
    for w in out:
        assert w.alternatives[0].word == w.word or abs(
            w.alternatives[0].sentence_score - next(a for a in w.alternatives if a.word == w.word).sentence_score
        ) < 1e-6
        assert w.margin >= 0


@pytest.mark.property
@given(lattices)
def test_deterministic(decoder, lat):
    assert decoder.decode(lat) == decoder.decode(lat)


@given(st.floats(0, 20), st.floats(0, 20))
def test_confidence_is_monotone(a, b):
    if a < b:
        assert confidence_from_margin(a) <= confidence_from_margin(b)


def test_context_picks_write(decoder):
    """Worked example: 'Please ___ to you soon' resolves to 'write' even when
    the reader prefers 'rate'."""
    def c(w, s):
        return Candidate(word=w, grascii="", reader_prob=0.5, base_score=s)
    lat = [[c("please", 0)], [c("rate", -0.5), c("write", -1.0), c("right", -1.2)],
           [c("to", 0)], [c("you", 0)], [c("soon", 0)]]
    assert decoder.decode(lat)[1].word == "write"
