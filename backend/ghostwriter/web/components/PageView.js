import { html } from "../html.js";

/** The page with a box on every outline (FR-6). Boxes are in the straightened
 * frame, so the image is rotated by the same angle intake used. */
export default function PageView({ page, imageUrl, focus, onSelect }) {
  const boxes = page.lines.flatMap((line, li) =>
    line.words.map((w, wi) => {
      if (!w.bbox) return null;
      const isFocus = focus?.line === li && focus?.word === wi;
      const cls = ["box", w.doubtful && "doubtful", w.pinned && "pinned", isFocus && "focus"].filter(Boolean).join(" ");
      return html`<rect key=${`${li}-${wi}`} class=${cls} x=${w.bbox.x - 2} y=${w.bbox.y - 2}
                        width=${w.bbox.w + 4} height=${w.bbox.h + 4} rx="3"
                        onClick=${() => onSelect({ line: li, word: wi })} />`;
    }),
  );
  return html`
    <section class="page" aria-label="Shorthand page">
      <div class="page-frame" style=${{ aspectRatio: `${page.width} / ${page.height}` }}>
        <img src=${imageUrl} alt="Uploaded shorthand page"
             style=${{ transform: page.angle ? `rotate(${-page.angle}deg)` : undefined }} />
        <svg viewBox=${`0 0 ${page.width} ${page.height}`} preserveAspectRatio="none" aria-hidden="true">${boxes}</svg>
      </div>
    </section>`;
}
