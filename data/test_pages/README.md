# Keyed test pages (TEST ONLY)

3 to 5 printed pages from pre-1929 Gregg books on the Internet Archive, about 1,000
words in all. Each page gets its own folder:

```
data/test_pages/<book>-p<page>/
  page.png     the plate, cropped to the shorthand
  key.txt      the printed key, one line of English per shorthand line
  SOURCE.md    title, year, Internet Archive URL, page number, "public domain"
```

Rules (enforced by `scripts/data_guard.py`, the data-guard hook and CI):
- Never train on these pages, and never put their keys into `training/` or `data/lm/`.
- Tune weights and the doubt threshold on validation pages only, not these.
