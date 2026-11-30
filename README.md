# Ghost Writer

**Photograph a page of Gregg shorthand and finally read what it says.**

Ghost Writer reads printed Gregg shorthand (1916, Pre-anniversary) and returns plain
English with a confidence for every word. Doubtful words are shaded, never hidden; click
one to see its alternatives, fix it, and the sentence re-reads around your fix.
Kiroween 2026 · Resurrection · Faizan Khan and Surajit Maji (NYU).

## How it reads (Option C, hybrid)

```
page ─▶ 3 intake ─▶ 4 word reader ─▶ 5 candidate lookup ─▶ 6 sentence decoder ─▶ 7 doubt gate
        OpenCV      gregg-vision       Grascii Search        KenLM beam search       │ doubtful words only
                    top-5 strokes      strokes → words       best-reading sentence   ▼
                                                                          8 checker (Qwen3-VL-2B, GPU)
                                                                            answers ONE NUMBER from the list
                                       9 result builder ◀── decoder re-runs with the checker's vote
```

The rule that makes the shading honest: **a model may rank, score or choose, but never
write English freely.** Every output word is a dictionary candidate for its outline,
and each of these guarantees has a property-based test:

| Property | Test |
|---|---|
| Every ink pixel in exactly one word box; re-running intake moves no box | `test_intake_properties.py` |
| Round trip: every one of the 15,832 dictionary entries finds itself | `test_lookup_properties.py` |
| Closed output · pinned stays pinned · honest shading · low margin is flagged | `test_decoder_properties.py` |
| Reader probabilities sum to 1 · checker cannot invent · votes never add a word | `test_reader_and_doubt_properties.py` |

## Run it locally (Windows PowerShell)

```powershell
cd ghost-writer
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e "backend[dev]"
cd backend; python -m pytest -q; cd ..
$env:GW_READER="static"; uvicorn ghostwriter.api:app --app-dir backend --port 8000
```
Open http://localhost:8000 and click **Try the demo page**. There is no Node.js and no
build step: FastAPI serves the React screen from `backend/ghostwriter/web/` (React loads
in the browser; `htm` stands in for JSX). The demo page uses drawn
strokes and hand-keyed reader guesses (it says so on screen). For real pages, install
the reader (`pip install -e "backend[reader]"`) and unset `GW_READER`.

## Built with Kiro
See [docs/kiro-usage.md](docs/kiro-usage.md). In short: 6 specs in EARS form with
correctness properties, 6 steering files, 8 hooks (property tests and WER gate on save,
data guard on stop, commit guard, build log), the Grascii MCP server, the
`gregg-shorthand` power, two custom agents, and the Kiro CLI running headless in CI.

## Repository map
See [docs/architecture.md](docs/architecture.md) for all 14 components and where each lives.

## Results
Measured numbers go in `eval/results/` once the keyed test pages are in
(`python eval/run_ablation.py`). Demo-page numbers are never reported as results.

## Credits and licence
MIT licence. Gregg dictionaries, the gregg-preanniversary datasets and the
gregg-vision reader come from the [Grascii](https://github.com/grascii/grascii)
project (MIT); Grascii needs a person to type the strokes, and Ghost Writer reads the
page and the sentence. Checker model: Qwen3-VL-2B-Instruct (Apache-2.0).
Test pages are public-domain Gregg books from the Internet Archive.
