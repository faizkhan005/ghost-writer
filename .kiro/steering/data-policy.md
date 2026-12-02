---
inclusion: always
---

# Data policy (QR-6)

- Use only MIT-licensed data (Grascii dictionaries, gregg-preanniversary-words and
  -phrases) and public-domain pages, plus our own handwriting.
- Every folder that holds an image must have a `SOURCE.md` giving title, year, URL and
  licence. `scripts/data_guard.py` fails the build otherwise.
- Keyed test pages in `data/test_pages/` are TEST ONLY. Never copy them, their keys or
  any line of their keys into `training/` or `data/lm/`. Never tune on them; tune on
  validation pages.
- No real private diaries and no personal data anywhere in the repo, the demo or the video.
- The demo page in `data/demo/` uses drawn strokes and hand-keyed reader guesses. Say so
  whenever it is shown; never present it as a measured result.
- Credit Grascii (MIT) in the README and the video.
- Derived data (`backend/ghostwriter/data/brief_forms_1916.tsv`) is built only from the
  Grascii dictionaries by a script in `scripts/`; never from test-page keys.
