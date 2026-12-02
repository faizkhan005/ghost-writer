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

- [x] 5. Real book page (Rip Van Winkle 1914, p. 3): first version merged 22 lines into 6
  - Rewrote line finding (line spacing from the row profile's autocorrelation, cut at the
    thinnest row between line centres) and word grouping (connected strokes assigned to
    lines by centre; overlapping or nearly touching strokes form one outline; word crops
    keep only their own strokes). Result: 21 lines, 326 outlines; demo and samples unchanged.
  - Bug found on the way: line spacing estimated as 4 px (autocorrelation's first lag); now
    taken after the first zero crossing.
  - _Requirements: 2.3, 2.4, 2.5_

- [x] 5.1 Drop punctuation marks so they are not read as words
  - The hosted app read Alice's quotes, period and "x" as "[?]", "ox", "ellipsis".
    Dropped by SHAPE (brief forms like "so she was" are nearly as small): groups made only
    of tick-sized strokes, side-by-side tick pairs (quotes, also inside word boxes), and
    small crossed "x" marks. Listed in `Segmentation.marks`, removed from the ink.
  - Alice p.3 left: 10 marks dropped, 49 outlines kept; Rip Van Winkle: 32 marks (periods
    and "=" hyphens), no outline lost; demo and sample pages unchanged.
  - [x]* 5.2 Property test: punctuation between outlines changes no outline box (P-INTAKE-3)
  - _Requirements: 2.4_

- [ ] 5.3 Two-column pages: split at the column rule before finding lines (Alice prints
  two columns; today each column must be uploaded on its own)
  - _Requirements: 2.3_

- [ ] 6. Manual word-box fix in the review screen (fallback if cutting fails)
  - _Requirements: 2.4_
