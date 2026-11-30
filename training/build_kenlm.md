# Building the KenLM 5-gram (sentence scorer, component 6)

Minutes on a laptop or in a Kaggle session (KenLM builds easily on Linux; on Windows use WSL).

1. Collect public-domain 1890–1930 letters and business prose (e.g. Project Gutenberg
   letter-writing manuals and business-correspondence books, and the English keys of
   Gregg books that are NOT used as test pages). Record each source in `data/lm/SOURCE.md`.
2. Normalize to one sentence per line, lower case, letters and apostrophes only:
   ```
   python -c "import sys,re; [print(' '.join(re.findall(r\"[a-z']+\", s.lower()))) for s in re.split(r'[.!?;\n]+', sys.stdin.read()) if s.strip()]" < raw.txt > corpus.txt
   ```
3. Check that no test-page key leaked in: `python scripts/data_guard.py` (after copying
   corpus.txt into `data/lm/`).
4. Build:
   ```
   pip install https://github.com/kpu/kenlm/archive/master.zip
   lmplz -o 5 --discount_fallback < corpus.txt > data/lm/period5.arpa
   build_binary data/lm/period5.arpa data/lm/period5.bin
   ```
5. Use it: `GW_LM_PATH=data/lm/period5.bin` and `pip install -e "backend[kenlm]"`.
   Re-run `python eval/check_wer.py --update` only after confirming WER improved.
