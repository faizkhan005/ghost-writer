# Design: Review screen and API

## API (`backend/ghostwriter/api.py`, FastAPI on Modal CPU)
| Route | In | Out |
|---|---|---|
| `GET /health` | – | `{ok, reader, checker}` |
| `POST /read` | multipart `file` | `PageResult` |
| `POST /demo` | – | `PageResult` of `data/demo/page.png`, with a demo note |
| `POST /fix` | `FixRequest {line_index, words[{candidates, bbox, reader_guesses}], pins{index: word}}` | `LineResult` |

`/fix` is stateless: the browser returns the line's candidate lattice (including any
checker votes), so any container can re-decode it. That keeps the serverless API
scale-to-zero friendly.

## Result types (`models.py`, component 9)
`PageResult{width, height, lines[LineResult{index, bbox, words[WordResult]}], checker_used, doubtful_count, notes}`;
`WordResult{index, bbox, word, confidence, margin, doubtful, pinned, checker_vote, reader_guesses, candidates, alternatives}`.

## Front end (`backend/ghostwriter/web/`, React with no build step, served by FastAPI)
No Node.js: React 19 loads as ES modules through an import map (pinned esm.sh URLs),
and `htm` tagged templates replace JSX, so the files run in the browser as written.
FastAPI mounts the folder at `/` with `StaticFiles` *after* the API routes, so the page
and the API share one origin (no CORS, no API URL setting) and one Modal deploy.
- `App.js`: upload / demo buttons, state machine idle → reading → ready → fixing, error banner.
- `components/PageView.js`: the image with an SVG overlay of word boxes; the focused word's box glows.
- `components/Transcript.js`: lines of word buttons; colour and a dotted underline from confidence;
  doubtful words get a "?" badge (not colour alone); pinned words a ✓.
- `components/WordPanel.js`: alternatives (probability bar + sources) and a free-text fix box.
- `api.js`: same-origin calls; `fixLine()` builds the FixRequest from the current line.
- Trade-off: no TypeScript (it needs a compiler). Types are documented by `models.py`.
- Export: copy to clipboard, download `.txt`, read aloud with `speechSynthesis`.
- Séance theme: near-black parchment background, warm candle accent, serif body text;
  contrast checked against WCAG AA.
