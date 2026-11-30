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

- [ ] 4. Run the fine-tune on Kaggle T4 and publish the ONNX reader
  - _Requirements: 2.3_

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
