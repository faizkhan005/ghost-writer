# How Ghost Writer uses Kiro

Draft for the Kiro write-up (Devpost). Every row points at files in this repo.

| Kiro feature | How we use it | Where |
|---|---|---|
| **Specs** | One spec per pipeline stage, requirements in EARS form copied from our FR/QR table, a design with a *Correctness properties* section, and tasks linked to requirement numbers. | `.kiro/specs/{page-intake, candidate-lookup, context-decoder, doubt-checker, recognizer-eval, review-screen}/` |
| **Property-based testing** | 16 property-based tests from the specs (for example closed output, pinned stays pinned, honest shading, checker cannot invent, stable intake, round trip) as Hypothesis tests; each docstring names its property ID and EARS criterion. They found 4 real bugs, listed below; a fifth (training) is now guarded by property P-TRAIN-1. | `backend/tests/` |
| **Steering** | Always on: `product.md` (scope and the "rank, never write" rule), `tech.md`, `structure.md`, `data-policy.md`. File-matched: `gregg-rules.md` only when lookup or MCP code is open, and `ml-eval.md` only for reader, decoder, eval and training code. | `.kiro/steering/` |
| **Hooks** | `PostFileSave`: property tests per stage, the WER regression gate, and the reader smoke eval. `Stop`: data guard. `PreToolUse`: blocks the agent's `git commit` if the data guard fails or WER rose by more than 1 point. `PostTaskExec`: agent appends to the build log. | `.kiro/hooks/*.json`, `scripts/hooks/guard_commit.py` |
| **MCP** | A Grascii MCP server, so the agent looks up real 1916 outlines ("which words share `U`?") instead of guessing, and uses the same lookup code as the app. | `.kiro/settings/mcp.json`, `backend/ghostwriter/mcp_server.py` |
| **Powers** | `gregg-shorthand`: the MCP server plus a skill with the Gregg rules and the "rank, never write" pattern, reusable by any shorthand project. | `powers/gregg-shorthand/` |
| **Custom agents** | `shorthand-expert`: a read-only reviewer that checks code against the Gregg notes, using the MCP tools. `ci-eval`: a headless agent with shell rights limited to our three check commands. | `.kiro/agents/` |
| **Kiro CLI** | GitHub Actions runs `kiro-cli chat --v3 --no-interactive --agent ci-eval`, which writes a report mapping any failure to its spec requirement. | `.github/workflows/ci.yml` |

## Bugs caught by testing properties
1. **Deskew turned pages the wrong way** (P-INTAKE-2, then a fixed 3° test): a 3° tilt became 6°.
2. **Straight pages drifted** by up to 3.25° when only a few outlines were present (P-INTAKE-2).
   Fixed by requiring enough marks and a clear sharpness gain before rotating.
3. **Upstream Grascii bug** (P-LOOKUP-1): Grascii 0.11.0 cannot search spellings that
   contain the disjoiner `\` (A\D, K\T, V\V). We added an exact-match index; the round
   trip now passes for all 15,832 entries.
4. **Silent failure**: our lookup wrapper hid that crash as "no candidates". It now
   serves exact hits whatever Grascii does.
5. **Label-shift bug in training** (found by measuring reading, not loss): with
   transformers 4.46–4.51 the first fine-tune read `ABOLESH` as `AOOLESH` and scored
   0.02 while its loss looked healthy. We reproduced it on a tiny model, compute the
   loss ourselves now, and added P-TRAIN-1 (`test_training_loss.py`) plus a gate that
   refuses to upload a reader that reads worse than the base.

## How to open this in Kiro
Open the `ghost-writer` folder (not its parent) so `.kiro/` is at the workspace root.
Install the backend in the Python that Kiro uses (`pip install -e "backend[dev]"`),
since the hooks and the MCP server call `python`. Then:
- Specs panel: open any spec, then run an open task.
- Agent Hooks panel: the 8 hooks appear; save `backend/ghostwriter/decoder.py` to see them run.
- MCP panel: `grascii` should show 4 tools.
- Powers panel → Add Custom Power → Import power from a folder → `powers/gregg-shorthand`.
- Chat: switch to the `shorthand-expert` agent and ask it to review `backend/ghostwriter/decoder.py`.
