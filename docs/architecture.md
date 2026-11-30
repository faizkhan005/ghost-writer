# Option C architecture: where each of the 14 components lives

Numbers match the architecture document's component table. One change from that
document: the review screen is no longer a separate Cloudflare Pages site. It is React
with no build step, served by the API itself, so the whole app is one Python service
and one Modal deploy, with no Node.js.

| # | Component | Code | Runs where | Status (Nov 30) |
|---|---|---|---|---|
| 1 | Review screen | `backend/ghostwriter/web/` (React, no build step, no Node) | served by the API | Works locally; clicked through in a browser |
| 2 | Ghost Writer API | `backend/ghostwriter/api.py`, `pipeline.py`; deploy `backend/modal_app.py` | Modal CPU, sleeps when idle | Runs locally; API tests pass; not deployed |
| 3 | Page intake | `backend/ghostwriter/intake.py` | inside the API | Done; property tests pass |
| 4 | Word reader | `backend/ghostwriter/reader.py` | inside the API | Fine-tuned v2 trained (Colab T4) and published as `faizanKhan11/gregg-vision-ghostwriter`; runs in PyTorch on CPU |
| 5 | Candidate lookup | `backend/ghostwriter/lookup.py` | inside the API | Done; round trip 15,832 / 15,832 |
| 6 | Sentence decoder | `backend/ghostwriter/lm.py`, `decoder.py` | inside the API | Done with the seed LM; KenLM 5-gram not yet built |
| 7 | Doubt gate | `backend/ghostwriter/doubt.py` | inside the API | Done; property tests pass |
| 8 | Checker | `checker_service/app.py` (vLLM, choice-constrained) | Modal L4, sleeps when idle | Written; not deployed or GPU-tested |
| 9 | Result builder | `backend/ghostwriter/models.py` | inside the API | Done |
| 10 | Model store | Hugging Face Hub: `faizanKhan11/gregg-vision-ghostwriter` | cloud | Published Nov 30 |
| 11 | Training notebook | `training/colab_reader.ipynb`, `finetune_reader.py`, `build_kenlm.md` | Colab T4 | Reader run done (9 min); KenLM not built |
| 12 | Grascii MCP server | `backend/ghostwriter/mcp_server.py` (launcher `mcp/grascii-mcp/server.py`) | our laptops | Done; tools verified with an MCP client |
| 13 | Kiro setup | `.kiro/`, `powers/gregg-shorthand/` | our laptops | Done |
| 14 | CI pipeline | `.github/workflows/ci.yml` | GitHub Actions | Written; runs on first push |

## One upload
1. Browser sends the image to `POST /read`.
2. Intake straightens it and cuts every word picture.
3. The reader gives 5 stroke guesses per word, all words in one batch.
4. Lookup turns guesses into candidate English words.
5. The decoder picks the best-reading sentence and scores each word (margin → confidence).
6. The doubt gate collects shaky words; none → step 8.
7. The checker gets all shaky words in one GPU call, answers one number each; the decoder
   re-runs those sentences with the votes.
8. The result builder returns words, scores and alternatives; the screen shades the shaky ones.
9. A fix sends only that line and its pins to `POST /fix`; steps 5–8 re-run for that line.
