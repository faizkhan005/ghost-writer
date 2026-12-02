---
inclusion: fileMatch
fileMatchPattern: ["backend/ghostwriter/lookup.py", "backend/tests/test_lookup_*.py", "mcp/**/*.py"]
---

# Gregg 1916 and Grascii: notes for lookup code

- Grascii is a keyboard spelling of Gregg strokes. Consonants are letters (`R`, `T`,
  `K`, `G`, `L`, `N`, `M`, `P`, `B`, `F`, `V`, `S`, `TH`, `SH`, `CH`, `J`, `D`), vowels
  are `A`, `E`, `I`, `O`, `U`. Marks such as `~`, `^`, `'`, `&`, `)` and `\` add detail
  (direction, joining, disjoining). Look forms up with the `grascii` MCP server rather
  than guessing.
- One outline can stand for several words. Gregg omits many vowels, so `RAT` covers
  rate, writ, ride, raid, late. Brief forms are very short: `RI` = write, `U` = you /
  your / who, `TH` = the, `O` = of. Only sentence context can choose: that is the
  decoder's job, never lookup's.
- Dictionaries: `:preanniversary` (1916 words) and `:preanniversary-phrases` (1924
  phrase book, joined outlines like "at this time"). `:anniversary` (1930) is a
  later-dialect path, out of scope for the demo.
- The 1916 dictionary lists base words only and leaves out most brief forms (a, and,
  in, was, is, are, be, by, at, had ...). Brief forms come from
  `ghostwriter/data/brief_forms_1916.tsv` (exact match only); endings are added in
  lookup: plural +S, past +D/+T, -ing +' (the -ing dot).
- Uncertainty 0 = exact strokes; 1 = similar strokes (our default); 2 = loose.
- Known upstream bug (grascii 0.11.0): spellings containing `\` crash its regex
  builder. `CandidateLookup` serves exact matches from its own index to work around it.
  Keep the round-trip property test (P-LOOKUP-1) green over the whole dictionary.
- Lookup never drops a dictionary match to "help" the decoder. It ranks; it does not decide.
