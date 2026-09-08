"""Run the held-out Text-to-SQL planner benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.text_to_sql_benchmark import (  # noqa: E402
    load_planner_benchmark,
    run_planner_benchmark,
)

RELEASE_THRESHOLDS = {
    "exact_accuracy": 0.80,
    "valid_plan_rate": 0.95,
    "mean_capability_score": 0.85,
}


def _parse_thresholds(values: list[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--fail-under values must use metric=score")
        name, raw_score = value.split("=", 1)
        score = float(raw_score)
        if not 0.0 <= score <= 1.0:
            raise ValueError("Text-to-SQL thresholds must be between 0 and 1")
        thresholds[name.strip()] = score
    return thresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            PROJECT_ROOT
            / "evaluation"
            / "datasets"
            / "text_to_sql_planner_heldout.json"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "llm", "hybrid"),
        default="deterministic",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-records", type=int)
    parser.add_argument(
        "--release-gate",
        action="store_true",
        help="enforce the production Text-to-SQL quality thresholds",
    )
    parser.add_argument(
        "--fail-under",
        action="append",
        default=[],
        metavar="METRIC=SCORE",
    )
    args = parser.parse_args(argv)

    records = load_planner_benchmark(args.dataset)
    if args.max_records:
        records = records[: args.max_records]
    results, aggregate = run_planner_benchmark(records, mode=args.mode)
    thresholds = dict(RELEASE_THRESHOLDS if args.release_gate else {})
    thresholds.update(_parse_thresholds(args.fail_under))
    failures = [
        f"{name}={aggregate.get(name, float('nan')):.4f} < {minimum:.4f}"
        for name, minimum in thresholds.items()
        if name not in aggregate or float(aggregate[name]) < minimum
    ]
    payload = {
        "aggregate": aggregate,
        "gate": {
            "passed": not failures,
            "thresholds": thresholds,
            "failures": failures,
        },
        "results": results,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    if failures:
        raise RuntimeError("Text-to-SQL threshold failure: " + "; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
