---
name: gregg-shorthand
description: Use when writing, testing or reviewing code that reads Gregg shorthand (1916 Pre-anniversary) or Grascii spellings - candidate lookup, brief forms, words that share an outline, or decoding a sentence from shorthand candidates. Explains the Grascii MCP tools and the "rank, never write" rule.
---

# Gregg shorthand for agents

## Setup
The `grascii` MCP server in this power needs the Ghost Writer backend installed in the
Python that Kiro launches:

```
pip install "ghostwriter[mcp] @ git+https://github.com/<your-org>/ghost-writer#subdirectory=backend"
```

## Tools
| Tool | Use it to |
|---|---|
| `search_grascii(grascii, uncertainty=1)` | list English words for a stroke spelling ("RAT" → rate, writ, ride, late…) |
| `reverse_lookup(word)` | get the 1916 spelling of a word ("write" → `RI`, a brief form) |
| `words_sharing_outline(word)` | find words only context can tell apart ("your" → You, Your, Who: all `U`) |
| `candidates_for(guesses)` | rank candidates for reader guesses exactly as a decoder would |

Always confirm a spelling or brief form with these tools before you put it in code,
a test or a comment. Do not guess Gregg forms from memory.

## Rules of the domain
See `references/gregg-rules.md`. In short: Gregg writes sounds, omits many vowels and
uses very short brief forms, so one outline often stands for several words. Strokes
alone cannot choose; the sentence does.

## The pattern: rank, never write
When building a reader for shorthand (or any ambiguous script):
1. A stroke reader proposes several spellings with probabilities.
2. A dictionary turns spellings into a closed list of candidate words.
3. A language model only scores sentences made from those candidates.
4. A large vision-language model, if used, may only pick a number from the list.
5. Confidence comes from the margin between the best and second-best reading, and
   every low-margin word is shown to the person as doubtful.
No model ever writes English freely, so every output word is traceable and the
confidence shading is honest. Test these as properties (closed output, pinned stays
pinned, honest shading, checker cannot invent).
