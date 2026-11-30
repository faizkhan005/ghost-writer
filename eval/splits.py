"""The ONE word split shared by training and evaluation (90 / 5 / 5 by word).

Split is decided by a hash of the English word, so every image of a word lands
in the same split and test outlines are never seen in training.
"""
import hashlib


def split_of(longhand: str) -> str:
    h = int(hashlib.sha1(longhand.strip().lower().encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 90 else ("val" if h < 95 else "test")
