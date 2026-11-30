// Talks to the Ghost Writer API. The page is served by the same FastAPI app,
// so every call is same-origin: no CORS, no API URL to configure.
// Shapes mirror backend/ghostwriter/models.py (component 9).

async function json(res) {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

/** @param {File} file  @returns {Promise<PageResult>} */
export async function readPage(file) {
  const form = new FormData();
  form.append("file", file);
  return json(await fetch("/read", { method: "POST", body: form }));
}

export async function readDemo() {
  return json(await fetch("/demo", { method: "POST" }));
}

export const demoImageUrl = "/demo/page.png";

/** Re-decode one line with the user's pins (FR-8). Stateless: the lattice goes back. */
export async function fixLine(line, pins) {
  const body = {
    line_index: line.index,
    pins,
    words: line.words.map((w) => ({ candidates: w.candidates, bbox: w.bbox, reader_guesses: w.reader_guesses })),
  };
  const fixed = await json(await fetch("/fix", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }));
  return { ...fixed, bbox: line.bbox };
}
