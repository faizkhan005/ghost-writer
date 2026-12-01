# Implementation plan: Word reader and evaluation

- [x] 1. Reader interface, `normalize()`, GreggVisionReader (PyTorch + ONNX), StaticReader
  - _Requirements: 1.1, 1.2, 1.3_
  - [x]* 1.1 Property test: probabilities sum to 1, unique, sorted (P-READER-1)
    - _Requirements: 1.1, 1.2_

- [x] 2. Shared word split `eval/splits.py`
  - _Requirements: 2.1_

- [x] 3. Training script with augmentation, ONNX export and Hub upload (`training/finetune_reader.py`)
  - Written; not yet run on Kaggle
  - _Requirements: 2.1, 2.2, 2.3_

- [x] 4. First fine-tune run (Colab T4, Nov 30): trained, but read at 0.02 (label-shift bug)
  - _Requirements: 2.3_
  - [x] 4.1 Own loss with one explicit shift; reading gate before upload
    - _Requirements: 2.4, 2.5_
  - [x]* 4.2 Test: a tiny reader trained with our loss reads its labels (P-TRAIN-1), passing on transformers 4.51.3 and 5.24
    - _Requirements: 2.4_
  - [x] 4.3 Re-run the fine-tune into `reader-v2` and publish
    - Distorted recall@5 0.64 → 0.99. Gate failed on its clean rule (greedy −8 points; beam top-1 −1 point);
      published with `--force-push` by team decision. ONNX export not supported for this decoder; PyTorch on CPU.
    - _Requirements: 2.3, 2.5_

- [x] 4.5 Unseen check: 300 phrase-book outlines (`reader_smoke.py --dataset phrases`)
  - Found bitonal, tight-cropped images read badly (recall@5 0.35); added crop preparation
    (training margin + soften bitonal): base 0.76, fine-tuned 0.62. Base reader is the default.
  - [x]* Property test P-READER-2 (`test_reader_prepare.py`)
  - _Requirements: 1.4, 3.1_

- [ ] 4.4 Compare base vs fine-tuned reader in the ablation on the keyed pages; ship the lower WER
  - _Requirements: 3.2_

- [x] 4.7 Training-free recall: top-10 spellings, list ≤ 20 (default), optional reader ensemble (`EnsembleReader`)
  - Unseen phrases, right word in list 0.763 → 0.813 (ensemble with v2: 0.833)
  - _Requirements: 1.1, 3.1_

- [x] 4.6 Fine-tune v3: words + 70% phrases, `prepare()` in training, bitonal augmentation; gate on held-out phrases
  - [x] Script and notebook ready; full script smoke-tested on CPU (`--smoke`)
  - [x] Trained on the team's RTX 4060 (11 min); gate passed. Held-out phrases, right word in list 0.767 → 0.937
  - [ ] Publish to the Hugging Face Hub (needs `huggingface-cli login` on the laptop)
  - _Requirements: 2.2, 2.3, 2.5, 3.1_

- [x] 5. Reader smoke eval script (`eval/reader_smoke.py`)
  - _Requirements: 3.1_

- [ ] 6. Nov 28 go/no-go: run reader_smoke on the base and fine-tuned reader
  - If top-5 recall is weak: ResNet-18 classifier fallback over the 15.8k words
  - _Requirements: 3.1_

- [x] 7. Ablation harness, metrics, WER regression gate, data guard
  - Verified on the demo page only
  - _Requirements: 3.2, 3.3, 3.4_

- [ ] 8. Key 3–5 public-domain pages into `data/test_pages/` and run the real ablation
  - _Requirements: 3.2, 3.4_

- [x] 9. Option B baseline script (`eval/baseline_b.py`)
  - Written; needs the checker app deployed on Modal
  - _Requirements: 3.2_
