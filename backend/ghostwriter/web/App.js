import { useCallback, useEffect, useMemo, useState } from "react";
import { html } from "./html.js";
import { demoImageUrl, fixLine, readDemo, readPage } from "./api.js";
import PageView from "./components/PageView.js";
import Transcript from "./components/Transcript.js";
import WordPanel from "./components/WordPanel.js";

const countDoubtful = (lines) => lines.reduce((n, l) => n + l.words.filter((w) => w.doubtful).length, 0);

export default function App() {
  const [status, setStatus] = useState("idle"); // idle | reading | ready | fixing
  const [error, setError] = useState(null);
  const [page, setPage] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [selected, setSelected] = useState(null); // {line, word}
  const [hovered, setHovered] = useState(null);
  const [pins, setPins] = useState({}); // {lineIndex: {wordIndex: word}}

  useEffect(() => () => { if (imageUrl?.startsWith("blob:")) URL.revokeObjectURL(imageUrl); }, [imageUrl]);

  const start = useCallback(async (load, url) => {
    setStatus("reading");
    setError(null);
    setPage(null);
    setSelected(null);
    setPins({});
    setImageUrl(url);
    try {
      setPage(await load());
      setStatus("ready");
    } catch (e) {
      setError(`The page could not be read: ${e.message}`);
      setStatus("idle");
    }
  }, []);

  const onFile = (file) => {
    if (file) start(() => readPage(file), URL.createObjectURL(file));
  };

  const applyFix = useCallback(async (ref, word) => {
    if (!page) return;
    const linePins = { ...(pins[ref.line] ?? {}), [ref.word]: word };
    setStatus("fixing");
    try {
      const fixed = await fixLine(page.lines[ref.line], linePins);
      const lines = page.lines.map((l, i) => (i === ref.line ? fixed : l));
      setPage({ ...page, lines, doubtful_count: countDoubtful(lines) });
      setPins({ ...pins, [ref.line]: linePins });
    } catch (e) {
      setError(`That fix could not be applied: ${e.message}`);
    } finally {
      setStatus("ready");
    }
  }, [page, pins]);

  const text = useMemo(
    () => page?.lines.map((l) => l.words.map((w) => w.word).join(" ")).join("\n") ?? "",
    [page],
  );
  const selectedWord = page && selected ? page.lines[selected.line]?.words[selected.word] : undefined;

  const download = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text + "\n"], { type: "text/plain" }));
    a.download = "ghost-writer-transcript.txt";
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const speak = () => {
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  };

  const summary = page && (page.doubtful_count === 0
    ? "No doubtful words."
    : `${page.doubtful_count} doubtful word${page.doubtful_count === 1 ? "" : "s"} marked with ?. Click one to check it.`);

  return html`
    <div class="app">
      <header class="masthead">
        <h1>Ghost Writer</h1>
        <p class="tagline">Gregg shorthand, read aloud from the other side. Every doubtful word is shown, never hidden.</p>
      </header>

      <section class="controls" aria-label="Choose a page">
        <label class="button primary">
          Upload a shorthand page
          <input type="file" accept="image/png,image/jpeg" hidden
                 onChange=${(e) => onFile(e.target.files?.[0])} />
        </label>
        <button class="button" onClick=${() => start(readDemo, demoImageUrl)}>Try the demo page</button>
        ${status === "reading" && html`<span class="status" role="status">Reading every outline…</span>`}
        ${status === "fixing" && html`<span class="status" role="status">Re-reading the sentence…</span>`}
      </section>

      ${error && html`<div class="banner error" role="alert">${error}</div>`}
      ${page?.notes.map((n) => html`<div key=${n} class="banner note">${n}</div>`)}

      ${page && imageUrl && html`
        <main class="workspace">
          <${PageView} page=${page} imageUrl=${imageUrl} focus=${hovered ?? selected} onSelect=${setSelected} />
          <section class="reading" aria-label="Transcript">
            <div class="summary">${summary}${page.checker_used ? " The checker re-read some of them." : ""}</div>
            <${Transcript} page=${page} selected=${selected} onSelect=${setSelected} onHover=${setHovered} />
            ${selectedWord && html`
              <${WordPanel} key=${`${selected.line}-${selected.word}`} word=${selectedWord}
                            busy=${status === "fixing"}
                            onPick=${(w) => applyFix(selected, w)} onClose=${() => setSelected(null)} />`}
            <div class="export">
              <button class="button" onClick=${() => navigator.clipboard.writeText(text)}>Copy text</button>
              <button class="button" onClick=${download}>Download .txt</button>
              ${"speechSynthesis" in window && html`<button class="button" onClick=${speak}>Read aloud</button>`}
            </div>
          </section>
        </main>`}

      <footer class="footer">
        Gregg 1916 (Pre-anniversary) printed pages. Dictionaries from the MIT-licensed Grascii project.
      </footer>
    </div>`;
}
