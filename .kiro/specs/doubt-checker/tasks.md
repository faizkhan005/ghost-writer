# Implementation plan: Doubt gate and checker

- [x] 1. Doubt gate: `collect()` builds one batch of CheckItems per page
  - _Requirements: 1.1, 1.2, 1.3_

- [x] 2. Answer validation and voting
  - _Requirements: 2.2, 3.1_
  - [x]* 2.1 Property test: checker cannot invent (P-CHK-1)
    - _Requirements: 2.2_
  - [x]* 2.2 Property test: vote never adds a word (P-CHK-2)
    - _Requirements: 2.2, 3.1_

- [x] 3. Pipeline integration: one checker call per page, re-decode touched lines, `checker_vote` on words
  - _Requirements: 1.3, 3.1, 3.2_

- [x] 4. Graceful degradation: ModalChecker returns no votes on any failure; page note
  - _Requirements: 4.1_
  - [x]* 4.1 Test: unreachable deployment gives `[None]` (P-CHK-3)
    - _Requirements: 4.1_

- [x] 5. Checker service on Modal: vLLM + `StructuredOutputsParams(choice=...)`, Transformers digit-mask fallback
  - `checker_service/app.py` (written; not yet deployed or run on a GPU)
  - _Requirements: 2.1, 2.3, 4.2_

- [x] 6. Deploy: `modal deploy checker_service/app.py`; run `modal run checker_service/app.py::smoke`
  - Deployed Dec 2 from GitHub Actions (`deploy-checker` button), no laptop install.
  - _Requirements: 2.3, 4.2_

- [ ] 7. Tune the doubt threshold on validation pages (target 10–20% of words doubtful)
  - _Requirements: 1.1_

- [ ] 8. Dec 1 go/no-go: ablation row "+ constrained checker" must lower WER
  - _Requirements: 3.1_
