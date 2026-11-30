import { useState } from "react";
import { html } from "../html.js";

function describe(sources) {
  return sources.map((s) => {
    if (s === "checker") return "checker's pick";
    if (s === "user-fix") return "your fix";
    if (s === "no-candidates") return "no dictionary match";
    const m = /^reader:(.+)->dict:(.+)$/.exec(s);
    return m ? `strokes ${m[1]} → dictionary ${m[2]}` : s;
  }).join("; ");
}

/** Alternatives and why each was suggested (FR-7); picking one pins it (FR-8). */
export default function WordPanel({ word, busy, onPick, onClose }) {
  const [typed, setTyped] = useState("");
  const submit = (e) => {
    e.preventDefault();
    if (typed.trim()) onPick(typed.trim().toLowerCase());
  };
  return html`
    <aside class="word-panel" aria-label=${`Alternatives for ${word.word}`}>
      <header>
        <h2>“${word.word}”</h2>
        <span class="conf">${Math.round(word.confidence * 100)}% confident</span>
        <button class="close" onClick=${onClose} aria-label="Close">×</button>
      </header>
      ${word.reader_guesses.length > 0 && html`
        <p class="strokes">Strokes read as: ${word.reader_guesses
          .map((g) => `${g.grascii} (${Math.round(g.prob * 100)}%)`).join(", ")}</p>`}
      <ol class="alts">
        ${word.alternatives.slice(0, 8).map((a) => html`
          <li key=${a.word}>
            <button type="button" class=${a.word === word.word ? "alt current" : "alt"}
                    disabled=${busy || (a.word === word.word && word.pinned)} onClick=${() => onPick(a.word)}>
              <span class="alt-word">${a.word}</span>
              <span class="bar" style=${{ width: `${Math.max(2, a.prob * 100)}%` }} aria-hidden="true"></span>
              <span class="alt-prob">${Math.round(a.prob * 100)}%</span>
            </button>
            <small>${describe(a.sources)}</small>
          </li>`)}
      </ol>
      <form class="typed" onSubmit=${submit}>
        <label>None of these? Type the word:
          <input value=${typed} onChange=${(e) => setTyped(e.target.value)} disabled=${busy} />
        </label>
        <button class="button" disabled=${busy || !typed.trim()}>Fix</button>
      </form>
    </aside>`;
}
