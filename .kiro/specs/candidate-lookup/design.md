# Design: Candidate lookup

## Approach
`backend/ghostwriter/lookup.py` wraps `grascii.searchers.GrasciiSearcher` (MIT) with
dictionaries `:preanniversary :preanniversary-phrases`, `uncertainty=1`,
`interpretation="all"`.

```
score(candidate) = log(reader prob of the guess) - 0.5 * edit_distance(guess, dictionary spelling)
```
Candidates are merged across the reader's top-5 guesses, keeping each word's best score,
then the top 10 are returned. Words are lower-cased (`I` stays upper case).

### Exact-match index (bug workaround)
Grascii 0.11.0 crashes building a regex for spellings containing the disjoiner `\`
(`A\D` Anno Domini, `K\T` Quantity, `V\V` Vice Versa). The round-trip property test
found it: 3 failures out of 15,832 entries. `CandidateLookup` builds its own
`grascii -> translations` index from the dictionary files and merges exact hits ahead
of Grascii's fuzzy results. Full sweep after the fix: 15,832 / 15,832 round-trip.

## Interfaces
```python
CandidateLookup(dictionaries=None, uncertainty=1, max_candidates=10)
  .search(grascii, uncertainty=None) -> list[(dict_grascii, english)]
  .reverse(word) -> list[grascii]
  .candidates(guesses: list[ReaderGuess]) -> list[Candidate]
```

## Correctness properties
- **Property 1 (P-LOOKUP-1): round trip.** *For any* dictionary entry (g, w),
  `search(g, 0)` contains w. **Validates: Requirement 1.1**
- **Property 2 (P-LOOKUP-2): deterministic.** *For any* guesses, two calls return equal
  lists. **Validates: Requirement 1.2**
- **Property 3 (P-LOOKUP-3): bounded, unique, sorted.** *For any* guesses, at most
  `max_candidates`, no duplicate words, scores non-increasing. **Validates: Requirement 1.3**

## Testing
`backend/tests/test_lookup_properties.py` samples real entries from the installed
dictionary. The Kiro agent can check expectations with the `grascii` MCP server.
