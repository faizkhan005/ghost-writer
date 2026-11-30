---
inclusion: always
---

# Tech stack and conventions

| Component | Built with | Runs where |
|---|---|---|
| 1 Review screen | React 19 in plain JavaScript (ES modules + `htm`, no build step, no Node.js) | served by the API (FastAPI `StaticFiles`) |
| 2 API | Python 3.11+, FastAPI | Modal CPU container that sleeps when idle |
| 3 Page intake | OpenCV, NumPy | inside the API |
| 4 Word reader | `faizanKhan11/gregg-vision-ghostwriter` (gregg-vision-v0.2.1 fine-tuned), PyTorch on CPU; ONNX export optional (Optimum's exporter rejects this RoBERTa decoder) | inside the API |
| 5 Candidate lookup | `grascii` (MIT) | inside the API |
| 6 Sentence decoder | KenLM 5-gram + beam search (pure-Python Witten-Bell fallback) | inside the API |
| 7 Doubt gate | plain Python | inside the API |
| 8 Checker | Qwen3-VL-2B-Instruct on vLLM, `StructuredOutputsParams(choice=...)` | Modal L4, sleeps when idle |
| 9 Result builder | Pydantic v2 | inside the API |
| 10 Model store | Hugging Face Hub | cloud |
| 11 Training | PyTorch on Kaggle T4 | Kaggle |
| 12 Grascii MCP server | MCP Python SDK | our laptops |
| 13 Kiro | specs, steering, hooks, agent, power | our laptops |
| 14 CI | GitHub Actions + Kiro CLI | GitHub |

## Conventions
- No Node.js anywhere. The review screen is React written with `htm` tagged templates
  (html`<div>…</div>`) instead of JSX, loaded through the import map in
  `backend/ghostwriter/web/index.html` (pinned esm.sh URLs). Do not add a bundler,
  `package.json`, JSX or TypeScript.
- Every stage passes probabilities or scores, never a single committed answer.
- No runtime agents: the app is a fixed pipeline, so answers are reproducible.
- The checker is optional at runtime. If Modal is down, it turns itself off and the page still reads.
- Tests: `pytest` + `hypothesis` in `backend/tests/`. Each property test's docstring
  names its property ID and the EARS requirement it proves.
- Settings come from `GW_*` environment variables (`backend/ghostwriter/config.py`).
- Run tests: `cd backend && python -m pytest -q`.
