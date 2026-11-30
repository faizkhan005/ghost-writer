"""Specs: .kiro/specs/recognizer-eval (reader output), .kiro/specs/doubt-checker"""
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.decoder import Decoder
from ghostwriter.doubt import (MAX_CHOICES, ModalChecker, apply_vote, collect,
                               validate_answer)
from ghostwriter.models import Candidate
from ghostwriter.reader import normalize

spelling = st.text(alphabet="ABDEFGIKLMNOPRSTUV", min_size=1, max_size=6)


@pytest.mark.property
@given(st.lists(st.tuples(spelling, st.floats(-50, 0)), min_size=1, max_size=12),
       st.integers(1, 10))
def test_reader_probabilities_sum_to_one(scored, k):
    """P-READER-1 / FR-3: WHEN the stroke reader scores an outline THE SYSTEM
    SHALL return probabilities that sum to 1."""
    out = normalize(scored, k)
    assert 1 <= len(out) <= k
    assert math.isclose(sum(g.prob for g in out), 1.0, rel_tol=1e-9)
    assert len({g.grascii for g in out}) == len(out)
    assert [g.prob for g in out] == sorted((g.prob for g in out), reverse=True)


@pytest.mark.property
@given(st.text(min_size=1, max_size=20))
def test_word_split_is_a_function_of_the_word(word):
    """P-SPLIT-1 (recognizer-eval 2.1): every image of a word lands in the same
    split, whatever its case or spacing, so test words are never trained on."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
    from splits import split_of
    assert split_of(word) == split_of(f"  {word}  ") == split_of(word.lower())
    assert split_of(word) in {"train", "val", "test"}


@pytest.mark.property
@given(st.one_of(st.text(max_size=8), st.integers(-5, 20), st.none(), st.booleans(),
                 st.floats(allow_nan=True)),
       st.integers(0, MAX_CHOICES))
def test_checker_cannot_invent(answer, n):
    """P-CHK-1: WHEN the checker answers THE SYSTEM SHALL accept only an index
    within the candidate list."""
    idx = validate_answer(answer, n)
    assert idx is None or 0 <= idx < n


cand_lists = st.lists(st.builds(lambda w: Candidate(word=w, grascii="", reader_prob=0.5, base_score=-1.0),
                                st.text(alphabet="abcdefg", min_size=1, max_size=5)),
                      min_size=0, max_size=12)


@pytest.mark.property
@given(cand_lists, st.one_of(st.none(), st.integers(-3, 15)))
def test_vote_never_adds_a_word(cands, idx):
    """P-CHK-2: a vote only ever goes to an existing candidate."""
    out = apply_vote(cands, idx)
    assert [c.word for c in out] == [c.word for c in cands]
    assert sum(c.checker_bonus > 0 for c in out) <= 1


def test_checker_failure_turns_itself_off():
    """P-CHK-3: no Modal deployment reachable -> every answer is None, no exception."""
    from ghostwriter.doubt import CheckItem
    items = [CheckItem(line=0, position=0, crop_png_b64="", sentence="____", choices=["a", "b"])]
    assert ModalChecker("ghost-writer-checker-that-does-not-exist").check(items) == [None]


def test_collect_sends_only_doubtful_words(lm):
    def c(w, s):
        return Candidate(word=w, grascii="", reader_prob=0.5, base_score=s)
    dec = Decoder(lm, doubt_threshold=100.0)  # everything with a choice is doubtful
    words = dec.decode([[c("please", 0)], [c("rate", -1), c("write", -1)]])
    items = collect(0, words, [np.zeros((5, 5), np.uint8)] * 2)
    assert [i.position for i in items] == [1]
    assert items[0].sentence.split()[1] == "____"
    assert set(items[0].choices) == {"rate", "write"}
