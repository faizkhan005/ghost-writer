---
inclusion: always
---

# Repository structure

```
backend/ghostwriter/   the API and the pipeline (one module per component)
  intake.py            3  page intake
  reader.py            4  word reader
  lookup.py            5  candidate lookup
  lm.py, decoder.py    6  sentence scorer + beam decoder
  doubt.py             7  doubt gate + 8 checker client
  models.py            9  result types
  pipeline.py, api.py  2  orchestration + FastAPI (also serves web/)
  web/                 1  review screen: React, no build step (index.html, App.js, components/)
backend/tests/         property-based tests (one file per spec)
checker_service/       8  Qwen3-VL-2B checker on Modal (vLLM)
training/              11 Kaggle reader fine-tune, ONNX export, KenLM build
eval/                  ablation, WER gate, reader smoke eval, Option B baseline
mcp/grascii-mcp/       12 MCP server
powers/gregg-shorthand/   our Kiro power (MCP server + Gregg skill)
scripts/               demo page, data guard, hook scripts
data/                  demo page, LM text, keyed test pages (each folder has SOURCE.md)
docs/                  architecture map, Kiro usage, kiro-log.md
.kiro/                 specs, steering, hooks, agents, MCP settings
```

Specs map to code: `page-intake` -> intake.py; `candidate-lookup` -> lookup.py;
`context-decoder` -> lm.py + decoder.py; `doubt-checker` -> doubt.py + checker_service/;
`recognizer-eval` -> reader.py + eval/ + training/; `review-screen` -> api.py + web/.
