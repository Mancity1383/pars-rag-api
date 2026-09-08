"""Validate independent PDF annotations and build an adjudication queue."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.jsonl import load_jsonl_rows, write_jsonl_atomic  # noqa: E402
from evaluation.pdf_annotation import (  # noqa: E402
    AnnotationValidationError,
    adjudication_reasons,
    compare_annotation_pair,
    validate_annotation_row,
)


def _load_jsonl(path: Path) -> dict[str, dict]:
    rows = load_jsonl_rows(path, unique_key="annotation_id")
    return {str(row["annotation_id"]): row for row in rows}


def _mean(metrics: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in metrics]
    return round(statistics.mean(values), 6) if values else None


def score_annotations(left_path: Path, right_path: Path) -> tuple[dict, list[dict]]:
    left = _load_jsonl(left_path)
    right = _load_jsonl(right_path)
    if set(left) != set(right):
        missing_left = sorted(set(right) - set(left))
        missing_right = sorted(set(left) - set(right))
        raise ValueError(
            f"Assignment ID mismatch; missing A={missing_left}, missing B={missing_right}"
        )

    pair_metrics = []
    queue = []
    completed_pairs = 0
    validation_failures = 0
    for annotation_id in sorted(left):
        left_row = left[annotation_id]
        right_row = right[annotation_id]
        statuses = {
            "A": (left_row.get("gold") or {}).get("status"),
            "B": (right_row.get("gold") or {}).get("status"),
        }
        if statuses["A"] not in {"complete", "adjudicated"} or statuses["B"] not in {
            "complete",
            "adjudicated",
        }:
            queue.append(
                {
                    "annotation_id": annotation_id,
                    "status": "blocked_waiting_for_annotation",
                    "reasons": ["independent_annotation_incomplete"],
                    "annotator_status": statuses,
                }
            )
            continue
        try:
            validate_annotation_row(left_row, require_complete=True)
            validate_annotation_row(right_row, require_complete=True)
        except AnnotationValidationError as exc:
            validation_failures += 1
            queue.append(
                {
                    "annotation_id": annotation_id,
                    "status": "blocked_invalid_annotation",
                    "reasons": ["schema_validation_failure"],
                    "error": str(exc),
                }
            )
            continue
        completed_pairs += 1
        metrics = compare_annotation_pair(left_row, right_row)
        pair_metrics.append(metrics)
        reasons = adjudication_reasons(metrics)
        if reasons:
            queue.append(
                {
                    "annotation_id": annotation_id,
                    "status": "needs_adjudication",
                    "reasons": reasons,
                    "metrics": metrics,
                }
            )

    aggregate = {
        "text_edit_disagreement_mean": _mean(pair_metrics, "text_edit_disagreement"),
        "block_detection_f1_mean": _mean(pair_metrics, "block_detection_f1"),
        "block_type_agreement_mean": _mean(pair_metrics, "block_type_agreement"),
        "reading_order_pair_agreement_mean": _mean(
            pair_metrics, "reading_order_pair_agreement"
        ),
        "table_detection_f1_mean": _mean(pair_metrics, "table_detection_f1"),
        "table_layout_exact_mean": _mean(pair_metrics, "table_layout_exact"),
        "table_cell_text_exact_mean": _mean(pair_metrics, "table_cell_text_exact"),
    }
    report = {
        "status": (
            "ready_for_adjudicated_gold"
            if completed_pairs == len(left) and not queue
            else "not_ready"
        ),
        "pages": len(left),
        "completed_pairs": completed_pairs,
        "validation_failures": validation_failures,
        "adjudication_queue_pages": len(queue),
        "aggregate": aggregate,
        "pair_metrics": pair_metrics,
        "thresholds": {
            "max_text_edit_disagreement": 0.02,
            "min_block_detection_f1": 0.9,
            "min_reading_order_pair_agreement": 0.95,
            "table_layout_exact_required": 1.0,
        },
    }
    return report, queue


def _markdown(report: dict[str, Any]) -> str:
    aggregate = report["aggregate"]

    def value(key: str) -> str:
        number = aggregate[key]
        return "n/a" if number is None else f"{number:.4f}"

    return "\n".join(
        [
            "# PDF double-annotation readiness",
            "",
            f"Status: **{report['status']}**",
            "",
            f"- Pages: {report['pages']}",
            f"- Completed independent pairs: {report['completed_pairs']}",
            f"- Schema validation failures: {report['validation_failures']}",
            f"- Pages in adjudication/waiting queue: {report['adjudication_queue_pages']}",
            "",
            "## Agreement (completed valid pairs only)",
            "",
            f"- Text edit disagreement: {value('text_edit_disagreement_mean')}",
            f"- Block detection F1: {value('block_detection_f1_mean')}",
            f"- Block type agreement: {value('block_type_agreement_mean')}",
            f"- Reading-order pair agreement: {value('reading_order_pair_agreement_mean')}",
            f"- Table detection F1: {value('table_detection_f1_mean')}",
            f"- Table layout exact: {value('table_layout_exact_mean')}",
            f"- Table cell text exact: {value('table_cell_text_exact_mean')}",
            "",
            "This report must remain `not_ready` until two independent human "
            "annotations are complete and every queued disagreement is adjudicated.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score A/B PDF annotations and create an adjudication queue."
    )
    parser.add_argument("--annotator-a", required=True, type=Path)
    parser.add_argument("--annotator-b", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fail-if-not-ready", action="store_true")
    args = parser.parse_args()
    report, queue = score_annotations(args.annotator_a, args.annotator_b)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "agreement_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "agreement_report.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    write_jsonl_atomic(args.output_dir / "adjudication_queue.jsonl", queue)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.fail_if_not_ready and report["status"] != "ready_for_adjudicated_gold":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
