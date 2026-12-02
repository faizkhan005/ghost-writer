"""Spec: .kiro/specs/candidate-lookup"""
from pathlib import Path

import grascii
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.lookup import FUNCTION_WORDS, inflect, inflections, load_brief_forms, normalize_word
from ghostwriter.models import ReaderGuess

DICT_DIR = Path(grascii.__file__).parent / "dictionary" / "preanniversary"


def _entries():
    out = []
    for f in sorted(DICT_DIR.iterdir()):
        if f.is_file() and len(f.name) == 1:
            for line in f.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    out.append((parts[0], parts[1]))
    return out


ENTRIES = _entries()


def test_dictionary_is_loaded():
    assert len(ENTRIES) > 10_000


@pytest.mark.property
@given(st.sampled_from(ENTRIES))
def test_round_trip(lookup, entry):
    """P-LOOKUP-1 / FR-4: WHEN any dictionary word's Grascii is searched THE
    SYSTEM SHALL include that word in the candidates."""
    grascii, english = entry
    words = {normalize_word(t) for _, t in lookup.search(grascii, uncertainty=0)}
    assert normalize_word(english) in words


@pytest.mark.property
@given(st.lists(st.tuples(st.sampled_from([g for g, _ in ENTRIES[:3000]]),
                          st.floats(0.01, 1.0)), min_size=1, max_size=5))
def test_candidates_deterministic_bounded_unique(lookup, raw):
    """P-LOOKUP-2/3: same input -> same output; at most max_candidates; no
    duplicate words; sorted best first."""
    total = sum(p for _, p in raw)
    guesses = [ReaderGuess(grascii=g, prob=p / total) for g, p in raw]
    a = lookup.candidates(guesses)
    b = lookup.candidates(guesses)
    assert a == b
    assert len(a) <= lookup.max_candidates
    assert len({c.word for c in a}) == len(a)
    assert [c.base_score for c in a] == sorted((c.base_score for c in a), reverse=True)


BRIEF_FORMS = load_brief_forms()
SINGLE_WORDS = [(g, e) for g, e in ENTRIES if e.isalpha() and len(e) >= 3 and "\\" not in g and e.lower() not in FUNCTION_WORDS]


def test_brief_forms_present():
    """The commonest words the 1916 dictionary leaves out are covered."""
    words = {w for _, w in BRIEF_FORMS}
    assert {"a", "and", "in", "is", "was", "are", "be", "by", "at", "had", "him"} <= words


@pytest.mark.property
@given(st.sampled_from(BRIEF_FORMS))
def test_brief_form_round_trip(lookup, entry):
    """P-LOOKUP-4 / FR-4: WHEN a brief form's Grascii is read THE SYSTEM SHALL
    offer that word."""
    grascii, word = entry
    assert normalize_word(word) in {c.word for c in lookup.candidates([ReaderGuess(grascii=grascii, prob=1.0)])} | {
        normalize_word(t) for _, t in lookup.search(grascii, uncertainty=0)}


@pytest.mark.property
@given(st.sampled_from(SINGLE_WORDS), st.sampled_from([("S", "s"), ("D", "ed"), ("'", "ing")]))
def test_ending_round_trip(lookup, entry, ending):
    """P-LOOKUP-4 / FR-4: WHEN a dictionary word's Grascii is read with a 1916
    ending stroke (S plural, D past, ' -ing dot) THE SYSTEM SHALL offer the
    inflected word among all its matches."""
    grascii, english = entry
    mark, suffix = ending
    want = inflect(english, suffix)
    assert want in {normalize_word(t) for _, t, _ in lookup._matches(grascii + mark)}


def test_inflect_spelling():
    assert [inflect(w, "s") for w in ("sister", "box", "story", "day")] == ["sisters", "boxes", "stories", "days"]
    assert [inflect(w, "ed") for w in ("settle", "rest", "stop", "open", "carry")] == [
        "settled", "rested", "stopped", "opened", "carried"]
    assert [inflect(w, "ing") for w in ("set", "curl", "make", "see", "die")] == [
        "setting", "curling", "making", "seeing", "dying"]
    assert [inflect(w, "s") for w in ("of", "in", "he", "into", "either")] == [None] * 5
    assert inflections("either", "ed") == []
    assert inflections("offer", "ed") == ["offered"]
    assert inflections("begin", "ing") == ["begining", "beginning"]


def test_write_example(lookup):
    """The project document's worked example: strokes r+t -> right/write/rate..."""
    words = {c.word for c in lookup.candidates([ReaderGuess(grascii="RAT", prob=0.6),
                                                 ReaderGuess(grascii="RI", prob=0.4)])}
    assert {"rate", "write"} <= words


def test_garbage_spelling_gives_no_candidates(lookup):
    assert lookup.candidates([ReaderGuess(grascii="))((", prob=1.0)]) == []
