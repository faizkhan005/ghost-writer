---
inclusion: fileMatch
fileMatchPattern: ["backend/ghostwriter/reader.py", "backend/ghostwriter/decoder.py", "backend/ghostwriter/lm.py", "backend/ghostwriter/doubt.py", "checker_service/**", "eval/**", "training/**"]
---

# Metrics, splits and honest reporting

## Splits
- Word split (`eval/splits.py`): 90/5/5 by a hash of the English word, so all images of
  a word share a split and test outlines are never seen in training. Training and eval
  must both import this one function.
- Page split: the 3–5 hand-keyed pages in `data/test_pages/` are test only.
- Tune `GW_W_READER`, `GW_W_LM`, `GW_W_CHECKER` and `GW_DOUBT_THRESHOLD` on validation
  pages only.

## Metrics
- Reader (QR-1): Grascii exact match top-1 and top-5; English recall@5 after lookup.
- Pages (QR-2): WER per system in the ablation, plus:
  - Fluent but wrong: wrong words that are real English and were not flagged.
  - Errors flagged: share of wrong words that were shaded as doubtful.
  These two columns are the evidence that C is safer than B, not just more accurate.

## Ablation rows (each must lower WER)
reader only -> + candidate lookup -> + KenLM decoder -> + constrained checker;
baseline B = Qwen3-VL-2B reading lines as shipped.

## Go / no-go
- Nov 28: reader top-5 recall on held-out words weak -> switch to the ResNet-18 classifier.
- Nov 30: if word cutting causes most WER, spend Dec 1 on intake instead of the checker.
- Dec 1: the checker must lower WER on validation pages, else ship A and show C as an experiment.

## Honest reporting
Report measured numbers only, with the number of pages and words. Never report
results from the demo page. If a stage does not help, say so in the table.
