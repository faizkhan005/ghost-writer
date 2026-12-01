"""Component 4 - Word reader.

Looks at one word picture and returns its top-k Grascii guesses with
probabilities that sum to 1 (property P-READER-1, FR-3).

Backends
  GreggVisionReader  grascii/gregg-vision-v0.2.1 (VisionEncoderDecoder, ViT + RoBERTa)
                     or our fine-tuned copy. Loads an ONNX export through Optimum
                     when the model folder holds one, else plain PyTorch.
  StaticReader       Guesses supplied up front. Used by the property tests and by
                     the demo page, so the rest of the pipeline can run before the
                     fine-tuned reader is ready. Never used for reported results.

Spec: .kiro/specs/recognizer-eval
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .models import ReaderGuess


class Reader(Protocol):
    def read(self, crops: Sequence[np.ndarray]) -> list[list[ReaderGuess]]: ...


def normalize(scored: Sequence[tuple[str, float]], top_k: int) -> list[ReaderGuess]:
    """Turn (grascii, log-score) pairs into a deduplicated top-k distribution.

    Duplicate spellings are merged with log-sum-exp. Probabilities are a softmax
    over the kept guesses, so they always sum to 1.
    """
    merged: dict[str, float] = {}
    for g, s in scored:
        g = g.strip().upper()
        if not g or not math.isfinite(s):
            continue
        if g in merged:
            hi, lo = max(merged[g], s), min(merged[g], s)
            merged[g] = hi + math.log1p(math.exp(lo - hi))
        else:
            merged[g] = s
    if not merged:
        return []
    kept = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    m = max(s for _, s in kept)
    exps = [math.exp(s - m) for _, s in kept]
    z = sum(exps)
    return [ReaderGuess(grascii=g, prob=e / z) for (g, _), e in zip(kept, exps)]


# Measured on gregg-preanniversary-words (the reader's training images): the
# outline fills ~93% of the frame's width and ~86% of its height.
MARGIN_X, MARGIN_Y = 0.035, 0.07


def prepare(crop: np.ndarray) -> np.ndarray:
    """Make any word picture look like the reader's training images.

    1. Crop tight to the ink, then add the training images' relative margin
       (intake's fixed padding, or none at all, both differ from training).
    2. Soften pure black-and-white pictures (bitonal book scans) with a light
       blur: training images have anti-aliased edges.
    On 100 unseen phrase-book outlines (bitonal, tight-cropped) this raised
    English recall@5 from 0.34; see docs/kiro-log.md for the measurements.
    """
    import cv2

    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bitonal = len(np.unique(gray)) <= 2  # judged on the input: cropping can drop grey edge pixels
    ys, xs = np.nonzero(gray < 128)
    if len(ys):
        gray = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = gray.shape
    px, py = max(1, round(w * MARGIN_X / (1 - 2 * MARGIN_X))), max(1, round(h * MARGIN_Y / (1 - 2 * MARGIN_Y)))
    gray = cv2.copyMakeBorder(gray, py, py, px, px, cv2.BORDER_CONSTANT, value=255)
    if bitonal:
        gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    return gray


class StaticReader:
    """Returns pre-set guesses in order. ``guesses[i]`` is used for the i-th crop."""

    def __init__(self, guesses: Sequence[Sequence[tuple[str, float]]], top_k: int = 5):
        self._guesses = [list(g) for g in guesses]
        self._i = 0
        self.top_k = top_k

    def read(self, crops: Sequence[np.ndarray]) -> list[list[ReaderGuess]]:
        out = []
        for _ in crops:
            raw = self._guesses[self._i] if self._i < len(self._guesses) else []
            self._i += 1
            # supplied values are probabilities; convert to log space for normalize()
            out.append(normalize([(g, math.log(max(p, 1e-12))) for g, p in raw], self.top_k))
        return out


class EnsembleReader:
    """Several readers' guesses merged into one distribution (log-sum-exp per
    spelling). On 300 unseen phrase outlines, base + fine-tuned raised the share of
    outlines whose right word is in the candidate list from 0.813 to 0.833."""

    def __init__(self, readers: Sequence[Reader], top_k: int = 10):
        self.readers = list(readers)
        self.top_k = top_k

    def read(self, crops: Sequence[np.ndarray]) -> list[list[ReaderGuess]]:
        per_reader = [r.read(crops) for r in self.readers]
        return [normalize([(g.grascii, math.log(max(g.prob, 1e-12))) for guesses in parts for g in guesses],
                          self.top_k)
                for parts in zip(*per_reader)]


def build_reader(model_ids: str, top_k: int = 10, device: str = "cpu") -> Reader:
    """'org/model' for one reader, or 'org/a,org/b' for an ensemble."""
    ids = [m.strip() for m in model_ids.split(",") if m.strip()]
    readers = [GreggVisionReader(m, top_k=top_k, device=device) for m in ids]
    return readers[0] if len(readers) == 1 else EnsembleReader(readers, top_k=top_k)


class GreggVisionReader:
    """Wraps the gregg-vision model card's inference recipe, with beam search
    returning ``top_k`` sequences and their scores."""

    def __init__(self, model_id: str, top_k: int = 5, device: str = "cpu", normalize_crops: bool = True):
        from transformers import AutoImageProcessor, AutoTokenizer

        self.top_k = top_k
        self.normalize_crops = normalize_crops
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        local = Path(model_id)
        if local.is_dir() and any(local.glob("*.onnx")):
            from optimum.onnxruntime import ORTModelForVision2Seq

            self.model = ORTModelForVision2Seq.from_pretrained(model_id)
            device = "cpu"  # the ONNX export runs on CPU, as in the API
        else:
            from transformers import VisionEncoderDecoderModel

            self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device).eval()
        self.device = device

    def read(self, crops: Sequence[np.ndarray], batch_size: int = 32) -> list[list[ReaderGuess]]:
        import torch

        results: list[list[ReaderGuess]] = []
        for start in range(0, len(crops), batch_size):
            batch = [c if c.ndim == 2 else c[..., 0] for c in crops[start : start + batch_size]]
            if self.normalize_crops:
                batch = [prepare(c) for c in batch]
            # Same call as the model card: processor(np.array([grayscale])) per image.
            pixel_values = torch.cat(
                [self.processor(np.array([c]), return_tensors="pt").pixel_values for c in batch]
            )
            with torch.no_grad():
                out = self.model.generate(
                    pixel_values.to(self.device) if hasattr(pixel_values, "to") else pixel_values,
                    max_new_tokens=12,
                    num_beams=max(self.top_k, 5),
                    num_return_sequences=self.top_k,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            texts = self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
            scores = out.sequences_scores.tolist()
            for i in range(len(batch)):
                pairs = list(zip(texts[i * self.top_k : (i + 1) * self.top_k],
                                 scores[i * self.top_k : (i + 1) * self.top_k]))
                results.append(normalize([(t.replace(" ", ""), s) for t, s in pairs], self.top_k))
        return results
