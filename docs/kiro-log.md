# Kiro build log

The `build-log` hook (`.kiro/hooks/build-log.json`) appends an entry here after each spec
task runs in Kiro. The first entry below was written by hand to record the initial build.

## 2026-11-30 Initial build (written outside Kiro, with Claude Code)
- Built components 2–9 and 12 in `backend/ghostwriter/`, the eval harness, the checker
  service, the training script, CI and the front end; wrote all six specs, steering,
  hooks, agents and the power.
- Requirements covered: FR-1–FR-9, QR-1–QR-3, QR-5, QR-6 (code paths); FR-10 in the UI.
- Tests: 27 passing, 16 of them property-based (200 examples each).
- Open: train the reader (Kaggle), build KenLM, key 3–5 test pages, deploy to Modal,
  run the real ablation.

## 2026-11-30 Review screen without Node.js
- Replaced the Vite + TypeScript front end with React in plain JavaScript (import map +
  htm), served by FastAPI at `/`. One service, one deploy, no build step.
- Files: `backend/ghostwriter/web/`, `api.py` (StaticFiles mount), `modal_app.py`, CI.
- Requirements: review-screen 1.1–3.3 clicked through in a browser; new API test for `/`.
