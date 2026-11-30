// htm binds JSX-like tagged templates to React.createElement, so the review
// screen is real React with no compiler: html`<div class=${x}>...</div>`.
import { createElement } from "react";
import htm from "htm";

export const html = htm.bind(createElement);
