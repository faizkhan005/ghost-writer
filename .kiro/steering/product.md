---
inclusion: always
---

# Ghost Writer: product

Ghost Writer reads a photo of a printed Gregg shorthand page (1916, Pre-anniversary)
and returns plain English with a confidence for every word. Kiroween 2026, category
Resurrection. Team: Faizan Khan, Surajit Maji (NYU). Submission closes Fri Dec 4,
2026, 2:00 PM PT. Features freeze Dec 1.

## Architecture: Option C (hybrid)
Option A's pipeline, plus a checker that re-reads only the doubtful words:
intake (OpenCV) -> word reader (gregg-vision, top 5 Grascii) -> candidate lookup
(Grascii Search) -> sentence decoder (KenLM beam search) -> doubt gate ->
checker (Qwen3-VL-2B, answers one number) -> decoder reruns -> result builder.
Option B (Qwen3-VL-2B writing freely) is only a baseline we beat.

## The rule that makes shading honest
A model may rank, score or choose. It may never write English freely.
- The decoder outputs only words from that outline's candidate list, or `[?]`.
- The checker answers only with an index into the candidate list; anything else is ignored.
- A user's pinned correction is never changed by any later re-decode.
- Every word below the doubt threshold is visibly marked, never silently guessed (QR-3).

## The user
Needs no shorthand knowledge: upload a page, read the English, fix only the shaded
words. Each fix re-reads the words around it.

## In scope
Gregg 1916 only; printed plates from public-domain pre-1929 books; the full pipeline;
the ablation table; a Halloween "séance" review screen that stays readable.

## Out of scope
Pitman, Teeline, Anniversary (1929) and Simplified (1949) Gregg; real private diaries
or any personal data; claims of expert accuracy (we report measured numbers only).
