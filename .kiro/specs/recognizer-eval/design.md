# Design: Word reader and evaluation

## Reader (`backend/ghostwriter/reader.py`)
- Model: `grascii/gregg-vision-v0.2.1` (MIT), `VisionEncoderDecoderModel`, ViT encoder +
  RoBERTa decoder, ~36M params. Preprocessing per its card: grayscale image →
  `ViTImageProcessor` (224×224, mean/std 0.5).
- Inference: beam search with `num_beams=5, num_return_sequences=5, output_scores=True`;
  `sequences_scores` go through `normalize()` (dedupe with log-sum-exp, softmax over the
  kept guesses), so probabilities always sum to 1.
- ONNX: if the model folder contains `*.onnx`, load with `optimum.onnxruntime.ORTModelForVision2Seq`.
- `StaticReader` feeds pre-set guesses (tests, demo page). Never used for reported numbers.

## Data
- `grascii/gregg-preanniversary-words` (MIT): 15,832 rows, columns `image`,
  `grascii_normalized`, `longhand`. `grascii/gregg-preanniversary-phrases` (MIT): 3,477 rows.
- Split: `eval/splits.py::split_of(longhand)` (SHA-1 of the word, mod 100).

## Training (`training/finetune_reader.py`, Kaggle T4, est. 2–4 h)
Augment (rotation ±5°, scale 0.8–1.2, erode/dilate, blur, paper noise) → fine-tune with
low LR → evaluate top-1/top-5 on val → export ONNX with Optimum → push to the Hub.

## Evaluation (`eval/`)
- `reader_smoke.py`: 200 held-out words → top-1, top-5, recall@5 (QR-1).
- `run_ablation.py`: keyed pages → WER / fluent-but-wrong / errors-flagged per row (QR-2).
- `check_wer.py`: regression gate (> 1 point → exit 2). Used by a Kiro hook and CI.
- `baseline_b.py`: Qwen3-VL-2B reads whole lines as shipped (Option B), written to
  `eval/results/baseline_b.json` and merged into the table.
- `scripts/data_guard.py`: SOURCE.md next to every image; no test key in training/ or data/lm/.

## Correctness properties
- **P-READER-1.** *For any* scored spellings and k, `normalize` returns 1..k unique
  guesses, sorted, summing to 1. **Validates: 1.1, 1.2**
- **P-SPLIT-1.** `split_of` is a pure function of the word, so train and test never share a word. **Validates: 2.1**
