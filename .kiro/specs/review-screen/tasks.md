# Implementation plan: Review screen and API

- [x] 1. FastAPI app: `/health`, `/read`, `/demo`, `/fix`; optional CORS from `GW_CORS_ORIGINS`
  - _Requirements: 1.1, 1.3, 3.2_
  - [x]* 1.1 API test: demo reads 3 lines; a fix pins the word and re-decodes the line
    - _Requirements: 1.3, 3.2_

- [x] 2. React screen with no build step (import map + htm), served by FastAPI at `/`
  - No Node.js. API test checks `/` and that `.js` is served as JavaScript.
  - _Requirements: 1.1_

- [x] 3. Page view with word boxes and focus highlight
  - _Requirements: 1.2, 2.2_

- [x] 4. Transcript with confidence shading, doubt badge, checker and pin marks
  - _Requirements: 2.1, 2.3, 3.3, 5.1, 5.2_

- [x] 5. Word panel: alternatives with sources; pick or type a fix → `/fix`
  - _Requirements: 3.1, 3.2_

- [x] 6. Copy, download .txt, read aloud
  - _Requirements: 4.1, 4.2_

- [x] 7. Click through the demo page in a browser
  - Done Nov 30: demo read, word panel, pick "rate" → pinned ✓ and line re-decoded; no console errors
  - _Requirements: 1.1–3.3_

- [ ] 8. Deploy: `modal deploy backend/modal_app.py` (API and screen together)
  - GitHub Actions button `deploy-app-modal`; settings baked in at deploy time (no Modal
    secret). Hugging Face Docker Spaces now need a paid plan, so the app lives on Modal.
  - _Requirements: 1.1_

- [ ] 9. Check upload of a real page, keyboard-only use, and read aloud
  - _Requirements: 1.1, 4.2, 5.2_
