"""WER regression gate, used by the Kiro hook and CI.

Re-runs the ablation on the keyed test pages and fails (exit 2) if the full
system's WER rose by more than 1 point over eval/results/baseline.json.
With no keyed pages yet it falls back to the demo page, so the gate is live
from day one; with --update it records the current WER as the new baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from run_ablation import RESULTS, run  # noqa: E402

TOLERANCE = 0.01  # one WER point
SYSTEM = "+ KenLM decoder"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="store current WER as the baseline")
    args = ap.parse_args()
    demo = not any((ROOT / "data" / "test_pages").glob("*/key.txt"))
    if not demo:
        try:  # keyed pages need the real reader; lightweight CI has no torch
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            print("keyed pages found, but torch/transformers are not installed: checking the demo page instead")
            demo = True
    res = run(demo=demo, use_checker=False)
    wer = res["rows"][SYSTEM]["wer"]
    base_file = RESULTS / ("baseline_demo.json" if demo else "baseline.json")
    label = "demo page" if demo else f"{len(res['pages'])} keyed pages"
    if args.update or not base_file.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        base_file.write_text(json.dumps({"wer": wer, "pages": res["pages"]}, indent=2), encoding="utf-8")
        print(f"WER baseline set: {wer:.3f} on {label}")
        return 0
    base = json.loads(base_file.read_text(encoding="utf-8"))["wer"]
    print(f"WER {wer:.3f} vs baseline {base:.3f} on {label}")
    if wer > base + TOLERANCE:
        print(f"WER rose by {100 * (wer - base):.1f} points (limit 1.0). Blocked.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
