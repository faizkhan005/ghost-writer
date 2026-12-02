# Kiro build log

The `build-log` hook (`.kiro/hooks/build-log.json`) appends an entry here after each spec
task runs in Kiro. The first entry below was written by hand to record the initial build.

## 2026-11-30 Initial build (written outside Kiro, with Claude Code)
- Built components 2–9 and 12 in `backend/ghostwriter/`, the eval harness, the checker
  service, the training script, CI and the front end; wrote all six specs, steering,
  hooks, agents and the power.
- Requirements covered: FR-1–FR-9, QR-1–QR-3, QR-5, QR-6 (code paths); FR-10 in the UI.
- Tests: 27 passing, 16 of them property-based (200 examples each).
- Open: train the reader (Kaggle), build KenLM, key 3–5 test pages, deploy to Modal,
  run the real ablation.

## 2026-11-30 Review screen without Node.js
- Replaced the Vite + TypeScript front end with React in plain JavaScript (import map +
  htm), served by FastAPI at `/`. One service, one deploy, no build step.
- Files: `backend/ghostwriter/web/`, `api.py` (StaticFiles mount), `modal_app.py`, CI.
- Requirements: review-screen 1.1–3.3 clicked through in a browser; new API test for `/`.

## 2026-11-30 Reader fine-tune, first run (Colab T4)
- Base reader, 200 test words: exact top-1 0.90 clean / 0.25 distorted; English recall@5 0.99 / 0.64.
- Fine-tune v1 trained in ~5 min with falling loss (0.34 → 0.19) but read at 0.02: transformers
  4.51 shifted the labels twice. Reproduced on a tiny model; fixed with our own loss.
- Added P-TRAIN-1 (`backend/tests/test_training_loss.py`, passes on 4.51.3 and 5.24) and a
  reading gate that blocks upload of a worse reader (recognizer-eval 2.4, 2.5).
- Tests: 31 passing locally (the 3 training tests skip in CI without torch).
- Open: re-run into `reader-v2`.

## 2026-11-30 Reader fine-tune v2 (Colab T4, 9 min)
- Eval loss 0.17 → 0.11 over 8 epochs; the reader now reads correctly.
- 200 test words, distorted: exact top-1 0.25 → 0.775, top-5 0.41 → 0.955, recall@5 0.64 → 0.99.
  Clean: top-1 0.90 → 0.89, top-5 0.98 → 0.98, recall@5 0.99 → 0.995.
- Reading gate (greedy, 300 val words) failed on its clean rule: 0.937 → 0.857. Not uploaded
  automatically; decision recorded in ml-eval.md.
- Team decision: publish anyway (`--force-push`). Live at huggingface.co/faizanKhan11/gregg-vision-ghostwriter.
  ONNX export unsupported for this decoder; the app runs the reader in PyTorch on CPU.

## 2026-12-01 Unseen-data check and crop preparation
- New benchmark: 300 outlines from the 1924 phrase book (never trained or tested on).
  Both readers read them badly as-is (recall@5 ~0.35). Diagnosis by ablation: the images are
  bitonal (2 grey levels vs ~5 in training) and cropped with no margin.
- Added `reader.prepare()`: training-image margin + soften bitonal crops. Base reader on
  unseen phrases: recall@5 0.35 → 0.76, top-1 0.01 → 0.44. Fine-tune v2: 0.62.
- Finding: fine-tune v2 generalises worse than the base; its "augmented" win was
  in-distribution (same augment function). Base reader is the default.
- Property test P-READER-2 (`test_reader_prepare.py`); suite: 34 passing.

## 2026-12-01 Raising candidate recall toward 90%
- Training-free: top-10 spellings and a 20-word list are now the default (unseen phrases
  0.763 → 0.813); `EnsembleReader` merges readers (base + v2: 0.833).
- v3 training: words + 70% of phrases (phrase split 70/10/20 in `eval/splits.py`), `prepare()`
  in training, bitonal scan augmentation, gate on the 20% held-out phrases. Smoke-tested the
  whole script on CPU first (caught a removed `warmup_ratio` option and a missing package).

## 2026-12-01 Reader v3 trained on a laptop RTX 4060
- 19,093 training pictures, 8 epochs, 11 minutes; eval loss 0.24 → 0.15; gate passed.
- 701 held-out phrases (never trained on): right word in candidate list 0.767 → 0.937,
  exact top-5 0.66 → 0.88, top-1 0.39 → 0.62. Words unchanged at 0.995.
- Windows fix: data loading stays in-process on Windows (workers cannot receive closures).
- Overfitting checks: no image leakage; with all text/stroke overlaps removed v3 still 0.937;
  train/held-out gap 5 points; holds 0.93–0.95 under four distortions it never trained on
  (base 0.61–0.76). Open: other books (keyed pages).

## 2026-12-01 First keyed page from another book: Rip Van Winkle (1914)
- Found on the Internet Archive; key = Irving's public-domain text (Wikisource).
- Intake merged 22 lines into 6 (no blank rows between lines on real pages). Rewrote line
  finding and word grouping; now 21 lines / 326 outlines. Fixed a 4-px line-spacing bug.
- Full pipeline WER: base 0.837, v3 0.810; oracle WER 0.598; only 52% of key words appear in
  any candidate list. Reading on this printing is the bottleneck. Recorded in ml-eval.md.

## 2026-12-02 Hosting, an in-scope test page, punctuation and brief forms
- Qwen checker deployed to Modal from GitHub Actions (`deploy-checker`); the app gets its own
  button (`deploy-app-modal`). Hugging Face Docker Spaces now need a paid plan: dropped.
- New test page in scope: Alice in Wonderland (1919), plates "conformed to the 1916
  Preanniversary Manual", p.3 left column, key = Carroll's text. Hosted app: WER 0.867.
- Intake drops printed punctuation by shape (P-INTAKE-3). Lookup adds 79 brief forms
  derived from the 1924 phrase book and the 1916 endings (+S, +D/T, +') (P-LOOKUP-4).
  Alice WER (v3, no checker) 0.750 → 0.650; right word in a list 0.73 → 0.90.
- Tests: 40 passing.
