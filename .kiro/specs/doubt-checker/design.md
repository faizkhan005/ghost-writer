# Design: Doubt gate and checker

## Flow (one page)
```
decoder -> collect() doubtful words -> ONE checker call (batched) -> validate_answer()
        -> apply_vote() (+1.0 checker_bonus, × w_checker) -> re-decode touched lines
```

## API side (`backend/ghostwriter/doubt.py`)
- `collect(line, words, crops) -> list[CheckItem]`: doubtful, unpinned, ≥ 2 candidates.
  The sentence has the word replaced by `____`; choices are the first 10 candidates.
- `validate_answer(answer, n) -> int | None`: only integers 1..n are accepted (booleans,
  text, floats, NaN and out-of-range numbers all give None).
- `apply_vote(candidates, idx)`: copy of the list, bonus on one existing candidate. It never adds a word.
- `ModalChecker`: `modal.Cls.from_name("ghost-writer-checker", "Checker")().check.remote(items)`.
  Any exception gives `[None] * n`; the page carries the note "Checker unavailable".

## GPU side (`checker_service/app.py`, Modal L4)
- Qwen3-VL-2B-Instruct as shipped (Apache-2.0), served with vLLM.
- Prompt: image + "Sentence: … ____ … Which numbered word is written in the image?
  Answer with the number only." + the numbered list.
- `SamplingParams(max_tokens=2, temperature=0, structured_outputs=StructuredOutputsParams(choice=["1",…,"n"]))`:
  the output is exactly one of the choices. (The `guided_*` fields were removed in vLLM
  0.12.) Fallback when vLLM is slow to start: Transformers with a logits mask that
  blocks every token except the allowed digits.
- `scaledown_window` keeps the container warm briefly, then it sleeps (cost ≈ $0 idle).

## Correctness properties
- **P-CHK-1 checker cannot invent.** *For any* answer value and list length n,
  `validate_answer` returns None or an index in [0, n). **Validates: 2.2**
- **P-CHK-2 vote never adds a word.** *For any* candidate list and index, the vote keeps
  the same words and marks at most one. **Validates: 2.2, 3.1**
- **P-CHK-3 checker failure never fails the page.** **Validates: 4.1**

## Tuning and go / no-go (Dec 1)
Tune the threshold on validation pages so 10–20% of words are doubtful. Keep the checker
only if it lowers WER on validation pages; otherwise ship A and show C as an experiment.
