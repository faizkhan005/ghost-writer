"""The ONE set of splits shared by training and evaluation.

Words (gregg-preanniversary-words): 90 / 5 / 5 by a hash of the English word, so every
image of a word lands in the same split and test outlines are never seen in training.

Phrases (gregg-preanniversary-phrases, 1924 phrase book): 70 / 10 / 20 by a hash of
the English phrase. The 20% "test" phrases are never trained on by any reader, so they
are the honest benchmark for joined outlines (reader_smoke.py --dataset phrases_test).
"""
import hashlib


def _bucket(text: str) -> int:
    return int(hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest(), 16) % 100


def split_of(longhand: str) -> str:
    h = _bucket(longhand)
    return "train" if h < 90 else ("val" if h < 95 else "test")


def phrase_split_of(longhand: str) -> str:
    # salted so the phrase split is independent of the word split
    h = _bucket("phrase:" + longhand)
    return "train" if h < 70 else ("val" if h < 80 else "test")
