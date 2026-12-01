# Requirements: Word reader and evaluation (components 4, 10, 11)

## Introduction
Fine-tune the 36M gregg-vision reader, serve it on CPU, and measure every stage
honestly. Source: FR-3, QR-1, QR-2, QR-6; architecture doc "Training and evaluation plan".

## Requirement 1: Reader output
#### Acceptance criteria
1. WHEN the reader scores an outline THE SYSTEM SHALL return its top 5 Grascii guesses with probabilities that sum to 1. (FR-3, property 4)
2. THE SYSTEM SHALL merge duplicate spellings and order guesses best first.
3. THE SYSTEM SHALL read all words on a page in batches, on CPU, using an ONNX export when one is present.
4. WHEN a word picture is read THE SYSTEM SHALL first give it the training images' relative margin and, if it is pure black and white, soften its edges. (P-READER-2)

## Requirement 2: Training
#### Acceptance criteria
1. THE SYSTEM SHALL split gregg-preanniversary-words 90/5/5 by English word, so test outlines are never seen in training.
2. THE SYSTEM SHALL train with rotation up to 5°, scale 0.8–1.2, stroke thickening and thinning, Gaussian blur and paper texture.
3. THE SYSTEM SHALL export the trained reader to ONNX and publish it to the Hugging Face Hub (model store).
4. WHEN the reader is trained THE SYSTEM SHALL score each output position against its own label, so the trained reader reads every stroke in order. (P-TRAIN-1)
5. WHEN a fine-tuned reader reads validation words worse than the base reader THE SYSTEM SHALL not publish it.

## Requirement 3: Evaluation
#### Acceptance criteria
1. THE SYSTEM SHALL report Grascii exact match at top-1 and top-5 and English recall@5 on held-out words, and on the 1924 phrase-book outlines that no reader was trained on. (QR-1)
2. THE SYSTEM SHALL report WER, fluent-but-wrong % and errors-flagged % on at least 3 keyed pages, for reader only, + lookup, + language model, + checker and baseline B. (QR-2)
3. WHEN a decoder or lookup change raises WER on the keyed pages by more than one point THE SYSTEM SHALL block the commit.
4. THE SYSTEM SHALL use only MIT data and public-domain pages, with a recorded source for every image, and never train on a test page. (QR-6)
