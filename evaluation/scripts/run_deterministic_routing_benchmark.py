"""Run the 200-query deterministic/LLM routing benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.deterministic_routing_benchmark import (  # noqa: E402
    run_routing_benchmark,
)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-under", type=float, default=0.0)
    args = parser.parse_args()

    results, aggregate = run_routing_benchmark()
    report = {
        "aggregate": aggregate,
        "failures": [r for r in results if not r["passed"]],
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    score = aggregate["end_to_end_accuracy"] or 0.0
    return 1 if score < args.fail_under else 0


if __name__ == "__main__":
    raise SystemExit(main())
