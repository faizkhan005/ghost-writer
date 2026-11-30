# Design: Context decoder

## Scoring
```
path score = w_reader  * Σ base_score       (reader prob + lookup penalty)
           + w_checker * Σ checker_bonus    (Option C vote, 0 for most words)
           + w_lm      * log P(sentence)    (language model, incl. </s>)
```
Weights and the doubt threshold come from `GW_*` settings and are grid-searched on
validation pages only (`ml-eval.md`).

## Language model (`lm.py`)
- `KenLMModel`: the planned 5-gram (`training/build_kenlm.md`), used when `kenlm` is
  installed and `GW_LM_PATH` ends in `.arpa`/`.bin`.
- `WittenBellLM`: interpolated trigram in pure Python, trained at start-up from a text
  file. Zero install, so laptops and CI always run. Seed text: `data/lm/seed_corpus.txt`.
- Both implement `begin() / advance(state, token) / end(state)`. Phrase candidates
  ("write me") are scored token by token.

## Search (`decoder.py`)
1. Beam search left to right (beam 8), states carry the LM state.
2. Coordinate ascent: swap one word at a time until no swap improves the sentence.
   This guarantees requirement 1.1 even when the beam prunes the best path.
3. For each position, rescore the sentence with every alternative there. Margin =
   best − best other (capped at 10). Confidence = 1 − ½·e^(−margin): 0.5 at a dead heat,
   strictly increasing, so honest shading holds by construction.
4. Pins replace the position's options with the pinned word only.

## Correctness properties
- **P-DEC-1 closed output.** *For any* lattice, each output word ∈ that position's candidates, or is `[?]` when there are none. **Validates: 1.2**
- **P-DEC-2 pinned stays pinned.** *For any* lattice and pins (including words not in the list), the pins hold on the first decode and on a re-decode of the output. **Validates: 3.1, 3.2**
- **P-DEC-3 honest shading.** *For any* two unpinned words, margin_a < margin_b ⇒ confidence_a ≤ confidence_b. **Validates: 2.2**
- **P-DEC-4 flagged below threshold.** doubtful ⇔ margin < threshold (or unknown). **Validates: 2.3**
- **P-DEC-5 deterministic; no single swap beats the output.** **Validates: 1.1, 1.3**

## Testing
`backend/tests/test_decoder_properties.py`; worked example "please ___ to you soon" → write.
