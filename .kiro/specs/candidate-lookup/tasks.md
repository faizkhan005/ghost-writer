# Implementation plan: Candidate lookup

- [x] 1. Wrap Grascii Search with caching and parse-error safety
  - _Requirements: 1.2, 1.5_

- [x] 2. Candidate scoring and merging across reader guesses
  - log(prob) minus 0.5 × edit distance; keep best per word; top 10; record sources
  - _Requirements: 1.3, 1.4, 1.6, 2.1_
  - [x]* 2.1 Property test: deterministic, bounded, unique, sorted (P-LOOKUP-2, P-LOOKUP-3)
    - _Requirements: 1.2, 1.3_

- [x] 3. Round-trip guarantee
  - [x]* 3.1 Property test: round trip over dictionary entries (P-LOOKUP-1)
    - Found the upstream `\` bug (3 / 15,832 entries)
    - _Requirements: 1.1_
  - [x] 3.2 Exact-match index workaround; full sweep 15,832 / 15,832
    - _Requirements: 1.1_

- [x] 4. Grascii MCP server exposing search, reverse lookup and shared outlines
  - `mcp/grascii-mcp/server.py`
  - _Requirements: 3.1_

- [ ] 5. Report the `\` bug upstream to grascii/grascii with the three failing entries

- [ ] 6. Measure English recall@5 after lookup with the fine-tuned reader (see recognizer-eval)
  - _Requirements: 1.1, 1.3_
