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

## Leakage warning (found Nov 30)
The base `grascii/gregg-vision-v0.2.1` was trained on gregg-preanniversary-words, so
our word split's test words are NOT unseen by the base model or by any fine-tune of it.
Treat clean-image reader scores as fit, not generalisation. Report
`reader_smoke.py --augment` and, above all, WER on the keyed book pages. Say this
plainly in the write-up.

## Reader results so far (200 test-split words, Colab T4, Nov 30)
| Reader | Images | Grascii top-1 | Grascii top-5 | English recall@5 |
|---|---|---|---|---|
| base gregg-vision-v0.2.1 | clean | 0.90 | 0.98 | 0.99 |
| base gregg-vision-v0.2.1 | augmented (seed 7) | 0.25 | 0.41 | 0.64 |
| fine-tune v1 (label-shift bug) | clean | 0.02 | 0.11 | 0.13 |
| fine-tune v1 (label-shift bug) | augmented (seed 7) | 0.00 | 0.055 | 0.08 |
| fine-tune v2 | clean | 0.89 | 0.98 | 0.995 |
| fine-tune v2 | augmented (seed 7) | 0.775 | 0.955 | 0.99 |

v2 training gate (300 val words, greedy reading, exact top-1): base 0.937 clean /
0.340 augmented; v2 0.857 clean / 0.800 augmented. The gate failed on its own clean
rule (−8 points > 5); the beam top-5 test above shows −1 point clean and +54 points
augmented top-5. The keyed book pages decide which reader ships (run the ablation
with both).

## Unseen check: phrase-book outlines (Dec 1) — the honest reader benchmark
`reader_smoke.py --dataset phrases --n 300`: 1924 phrase-book outlines that NO reader was
trained or tested on (different book, joined outlines, bitonal, tight-cropped).
The "augmented" benchmark above is NOT a fair before/after: the fine-tune was trained
with the same `augment()` function, so it is in-distribution for v2.

| Reader | Crop preparation | Grascii top-1 | top-5 | English recall@5 |
|---|---|---|---|---|
| base | off | 0.01 | 0.06 | 0.35 |
| fine-tune v2 | off | 0.01 | 0.07 | 0.34 |
| **base** | **on** | **0.44** | **0.64** | **0.76** |
| fine-tune v2 | on | 0.11 | 0.26 | 0.62 |

Crop preparation (`reader.prepare`): training-image margin + soften bitonal pictures.
On the words test split it is near-neutral (recall@5 0.99 for both readers).
Decision: ship the BASE reader with preparation until keyed book pages say otherwise.
Lesson: judge a reader on data from a different source than its training data.

## Candidate recall is the ceiling (Dec 1)
The decoder and checker can only CHOOSE from the candidate list, so "right word in
list" caps the pipeline. Training-free changes, 300 unseen phrases, base + prepare:

| Change | Right word in list | Avg list |
|---|---|---|
| top-5 spellings, list ≤ 10 (old default) | 0.763 | 3.8 |
| **top-10 spellings, list ≤ 20 (new default)** | **0.813** | 6.6 |
| + uncertainty 2 | 0.823 | 8.2 |
| base + v2 ensemble | 0.833 | 6.7 |
| base + 2 rescaled reads + v2 | 0.843 | 7.3 |

## Fine-tune v3 (Dec 1, RTX 4060 laptop, 11 min) — the reader to ship
Words + 70% of phrases (×2), `prepare()` in training, bitonal scan augmentation.
Scored with the app's settings (top-10 spellings, list ≤ 20). `phrases_test` = 701
held-out phrases no reader trained on; words = 200 test-split words.

| Reader | phrases_test: right word in list | top-5 | top-1 | words: right word in list | top-1 |
|---|---|---|---|---|---|
| base | 0.767 | 0.663 | 0.394 | 0.995 | 0.835 |
| **v3** | **0.937** | **0.884** | **0.624** | **0.995** | 0.785 |
| base + v3 ensemble | 0.929 | 0.884 | 0.619 | 1.000 | 0.835 |

Gate (greedy, 300 each): held-out phrases 0.393 → 0.623, val words 0.850 → 0.817: passed.
Decision: v3 is the reader. Target (≥ 0.90 right word in list on unseen outlines) met.

### Overfitting checks for v3 (right word in list)
- Leakage: 0 of 701 held-out phrases share an image with training; 2 share English
  text, 19 share a stroke spelling. With every overlap removed (647 phrases): base
  0.754, v3 **0.937**, unchanged.
- Train vs held-out gap: v3 0.989 on 700 trained-on phrases vs 0.937 held out (5 points);
  base 0.797 vs 0.767. Mild memorisation; held-out still +17 points over base.
- Training curve: val loss fell every epoch, 0.241 → 0.153, never rose.
- Distortions never used in training (held-out phrases):
  | Distortion | base | v3 |
  |---|---|---|
  | JPEG quality 25 | 0.608 | 0.937 |
  | half resolution | 0.705 | 0.932 |
  | perspective warp | 0.685 | 0.953 |
  | speckle noise | 0.762 | 0.929 |
- Not yet tested: other books and printings. All phrases come from the 1924 phrase
  book; keyed pages from different books are the remaining out-of-source test.

## First out-of-source page: Rip Van Winkle (1914), printed page 3 (Dec 1)
`data/test_pages/rip-van-winkle-1914-p3`: 21 lines, 326 outlines, ~410 key words of
connected literary prose. Full pipeline (intake → reader → lookup → seed-LM decoder):

| Reader | WER | Oracle WER (best choice from the lists) |
|---|---|---|
| base | 0.837 | – |
| v3 | **0.810** | **0.598** |

- Only 52% of the passage's distinct words appear in ANY candidate list on the page
  (vs 94% right-word-in-list on phrase-book outlines). Reading is the main bottleneck on
  this printing; the decoder adds ~21 points on top (seed LM is business letters).
- The checker cannot help where the right word is not in the list.
- Honest claim for the write-up: strong on dictionary/phrase-book outlines, weak on
  connected text from other books. Doubt shading flagged 245 of 326 words on this page.

## In-scope page: Alice in Wonderland (1919, 1916 plates), p.3 left column (Dec 2)
`data/test_pages/alice-1919-p3-left`: 10 lines, 60 key words. Hosted app (base reader,
Qwen checker on, Modal): WER 0.867; it read quotes/periods as words and could not output
was/and/in/a. Same page locally, seed-LM decoder, NO checker:

| Code | Reader | Alice WER | right word in a list | Rip Van Winkle WER | in a list |
|---|---|---|---|---|---|
| before (8f9e4c1) | base | 0.817 | 0.63 | 0.837 | 0.75 |
| after: punctuation + brief forms + endings | base | **0.700** | **0.87** | 0.824 | 0.82 |
| before (8f9e4c1) | v3 | 0.750 | 0.73 | 0.810 | 0.76 |
| after | v3 | **0.650** | **0.90** | **0.778** | 0.83 |

- Brief forms matched at edit distance 1 first: lists filled with us/we/i/be and WER ROSE
  (Alice base 0.850, v3 0.767). Exact-only brief forms gave the table above.
- Hosted (checker on) 0.867 vs local no-checker 0.817 on the same code and reader: on this
  one page the checker did not help. Measure the checker row on more pages before claiming it.
- After redeploy (Dec 2): hosted app with checker 0.867 again ("elision ofs beginning ...")
  vs 0.700 locally with the same code and base reader, no checker. Two of its errors were a
  lookup bug (endings on function words: ofs, ined, intoed, hed) - fixed; the rest are the
  checker's picks. Until the checker row is measured on all keyed pages, treat it as
  HURTING accuracy on book pages (go/no-go rule, Dec 1).
- Remaining: "once or twice" lost to "youngsters" (an ending candidate); "begining" (both
  spellings offered, the seed LM knows neither); two-column pages need one upload per column.

## Label-shift bug (found Nov 30)
transformers 4.46–4.51 shift the labels a second time inside VisionEncoderDecoder's
loss, so v1 learned to predict the token after the right one (it read ABOLESH as
AOOLESH) while its eval loss still fell to 0.19. Rules from now on:
- Train only with `finetune_reader.seq2seq_loss` (one explicit shift), never with
  `labels=` passed to the model. Test: `backend/tests/test_training_loss.py`.
- Judge a reader by READING (generate) scores, never by loss alone. The training script
  measures reading before and after and refuses to upload a reader that got worse.

The base reader is strong on clean dictionary images and weak under scan-like
distortion: that gap is what the augmented fine-tune is for.

## Stroke spelling format
The dataset writes `A-B-A-K`; the tokenizer splits on `-`, and decoding fuses tokens to
`ABAK`. Compare spellings without separators (`reader_smoke.canonical`). Training labels
may keep the hyphens.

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
