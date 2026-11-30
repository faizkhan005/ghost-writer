# Language model text

`seed_corpus.txt` was written by the Ghost Writer team in the style of period business
letters. It exists only so the decoder works on any laptop from the first day. It is not
a source of reported results.

Replace it before the Nov 30 go/no-go with the KenLM 5-gram described in
`training/build_kenlm.md`, trained on public-domain 1890–1930 letters and business prose.
Record every source text here: title, year, URL and licence (public domain).

Keyed test pages (`data/test_pages/`) must never be added to the LM corpus.
