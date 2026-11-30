# Implementation plan: Context decoder

- [x] 1. Language model interface with KenLM and Witten-Bell backends
  - _Requirements: 1.4_

- [x] 2. Beam search + coordinate ascent over the lattice
  - _Requirements: 1.1, 1.2, 1.3_
  - [x]* 2.1 Property tests: closed output, deterministic, no single swap beats output (P-DEC-1, P-DEC-5)
    - _Requirements: 1.1, 1.2, 1.3_

- [x] 3. Margins, confidence, alternatives with sources
  - _Requirements: 2.1, 2.2, 2.3, 2.4_
  - [x]* 3.1 Property tests: honest shading, flagged below threshold (P-DEC-3, P-DEC-4)
    - _Requirements: 2.2, 2.3_

- [x] 4. Pins and the stateless `/fix` endpoint (re-decodes one line)
  - _Requirements: 3.1, 3.2, 3.3_
  - [x]* 4.1 Property test: pinned stays pinned (P-DEC-2)
    - _Requirements: 3.1, 3.2_

- [ ] 5. Build the KenLM 5-gram on public-domain 1890–1930 letters (`training/build_kenlm.md`)
  - _Requirements: 1.4_

- [ ] 6. Grid-search `w_reader`, `w_lm`, `doubt_threshold` on validation pages
  - _Requirements: 1.1, 2.3_

- [ ] 7. Time a 100-outline page end to end on a laptop CPU (< 60 s)
  - _Requirements: 1.5_

- [ ] 8. Optional: Qwen3-0.6B sentence scorer behind a flag, for comparison
  - _Requirements: 1.1_
