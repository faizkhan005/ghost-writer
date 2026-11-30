"""Kiro PreToolUse hook: block the agent's `git commit` if the data guard fails
or WER on the keyed pages rose by more than one point.

Kiro passes the hook context as JSON on stdin (hook_event_name, tool_name,
tool_input, ...). Anything that is not a git commit passes straight through.
Exit 2 blocks the tool call; stderr is shown to the agent.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    try:
        ctx = json.load(sys.stdin)
    except Exception:
        return 0
    command = json.dumps(ctx.get("tool_input", ""))
    if "git commit" not in command and "git\\\" commit" not in command:
        return 0
    for script in (ROOT / "scripts" / "data_guard.py", ROOT / "eval" / "check_wer.py"):
        r = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(f"Commit blocked by {script.name}:\n{r.stdout}{r.stderr}")
            return 2
    print("guard_commit: data guard ok, WER within 1 point")
    return 0


if __name__ == "__main__":
    sys.exit(main())
