"""Train and serialize a leakage-safe PDF page router artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.jsonl import load_jsonl_rows  # noqa: E402
from evaluation.page_router_training import train_router  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train ExtraTrees, histogram gradient boosting and MLP page "
            "routers with document-grouped cross-validation."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metrics-output", type=Path)
    parser.add_argument("--cost-weight", type=float, default=0.025)
    parser.add_argument("--adaptive-cost", type=float, default=1.0)
    parser.add_argument("--docling-cost", type=float, default=6.0)
    args = parser.parse_args()

    rows = load_jsonl_rows(args.input, require_rows=True)
    artifact = train_router(
        rows,
        parser_costs={
            "adaptive": args.adaptive_cost,
            "docling": args.docling_cost,
        },
        cost_weight=args.cost_weight,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(artifact, args.output)
    metrics = {key: value for key, value in artifact.items() if key != "models"}
    metrics_path = args.metrics_output or args.output.with_suffix(".metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
