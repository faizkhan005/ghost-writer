# Implementation plan: Page intake

- [x] 1. Image loading and binarization
  - `load_gray`, `binarize` (Otsu) in `backend/ghostwriter/intake.py`
  - _Requirements: 1.1, 1.2_

- [x] 2. Skew estimation and rotation
  - Projection-profile search ±5°, guards for small/sparse pages
  - _Requirements: 2.1, 2.2_
  - [x]* 2.1 Property test: stable intake (P-INTAKE-2)
    - Found two bugs while writing it: rotation direction was reversed, and sparse pages drifted by up to 3.25°. Both fixed.
    - _Requirements: 2.2_

- [x] 3. Line finding and word cutting
  - Row runs with small-gap merging; column runs with a 35%-of-band-height word gap
  - _Requirements: 2.3, 2.4, 2.5, 2.6_
  - [x]* 3.1 Property test: every ink pixel in exactly one box (P-INTAKE-1)
    - _Requirements: 2.3_

- [x] 4. Upload limits in the API (`/read`: 400 on bad image, 413 over 15 MB)
  - _Requirements: 1.2, 1.3_

- [ ] 5. Tune `line_gap` / `word_gap` on the first real test page
  - Measure how much WER comes from merged or split outlines (Nov 30 go/no-go)
  - _Requirements: 2.4, 2.5_

- [ ] 6. Manual word-box fix in the review screen (fallback if cutting fails)
  - _Requirements: 2.4_
