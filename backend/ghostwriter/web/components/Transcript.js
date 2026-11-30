import { html } from "../html.js";

/** Words shaded by confidence (FR-6, QR-3). Doubt is shown by a "?" badge and a
 * dotted underline as well as by colour, so it never relies on colour alone. */
export default function Transcript({ page, selected, onSelect, onHover }) {
  return html`
    <div class="transcript">
      ${page.lines.map((line, li) => html`
        <p key=${li} class="line">
          ${line.words.map((w, wi) => {
            const ref = { line: li, word: wi };
            const isSel = selected?.line === li && selected?.word === wi;
            const label = `${w.word}, ${Math.round(w.confidence * 100)}% confident`
              + (w.doubtful ? ", doubtful" : "") + (w.pinned ? ", fixed by you" : "")
              + (w.checker_vote ? ", checker voted" : "");
            const cls = ["word", w.doubtful && "doubtful", w.pinned && "pinned", isSel && "selected"].filter(Boolean).join(" ");
            return html`
              <button key=${wi} type="button" class=${cls} style=${{ "--conf": w.pinned ? 1 : w.confidence }}
                      aria-label=${label} title=${label}
                      onClick=${() => onSelect(ref)}
                      onMouseEnter=${() => onHover(ref)} onMouseLeave=${() => onHover(null)}
                      onFocus=${() => onHover(ref)} onBlur=${() => onHover(null)}>
                ${w.word}
                ${w.doubtful && html`<sup class="badge" aria-hidden="true">?</sup>`}
                ${w.pinned && html`<sup class="badge pin" aria-hidden="true">✓</sup>`}
                ${w.checker_vote && !w.pinned && html`<sup class="badge chk" aria-hidden="true">◆</sup>`}
              </button>`;
          })}
        </p>`)}
    </div>`;
}
