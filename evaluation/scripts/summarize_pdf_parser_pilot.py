"""Summarize a diagnostic PDF parser pilot without overstating proxy labels."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.jsonl import load_jsonl_rows  # noqa: E402


def _percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def summarize(rows: list[dict[str, Any]], primary: str) -> dict[str, Any]:
    if not rows:
        raise ValueError("Pilot input has no rows")
    keys = [(str(row.get("document_id") or ""), int(row["page_number"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Pilot input contains duplicate document/page rows")
    parser_names = sorted(
        {name for row in rows for name in (row.get("outcomes") or {})},
        key=lambda name: (name != primary, name),
    )
    if primary not in parser_names:
        raise ValueError(f"Primary parser is absent: {primary}")

    parser_summary = {}
    diagnostics = []
    for parser in parser_names:
        outcomes = [row["outcomes"][parser] for row in rows if parser in row["outcomes"]]
        latencies = [float(outcome["latency_ms"]) for outcome in outcomes]
        warm_latencies = [
            float(outcome["latency_ms"])
            for outcome in outcomes
            if str(outcome.get("timing_phase") or "").startswith("warm")
        ]
        cold_count = sum(
            str(outcome.get("timing_phase") or "").startswith("cold")
            for outcome in outcomes
        )
        utilities = [float(outcome["utility"]) for outcome in outcomes]
        parser_summary[parser] = {
            "pages": len(outcomes),
            "utility_mean": round(statistics.mean(utilities), 6),
            "utility_median": round(statistics.median(utilities), 6),
            "text_quality_mean": round(
                statistics.mean(float(outcome["text_quality"]) for outcome in outcomes),
                6,
            ),
            "structure_quality_mean": round(
                statistics.mean(
                    float(outcome["structure_quality"]) for outcome in outcomes
                ),
                6,
            ),
            "latency_ms_median": round(statistics.median(latencies), 3),
            "latency_ms_p95": round(_percentile(latencies, 0.95), 3),
            "latency_ms_mean": round(statistics.mean(latencies), 3),
            "warm_latency_pages": len(warm_latencies),
            "warm_latency_ms_median": (
                round(statistics.median(warm_latencies), 3)
                if warm_latencies
                else None
            ),
            "warm_latency_ms_p95": (
                round(_percentile(warm_latencies, 0.95), 3)
                if warm_latencies
                else None
            ),
            "cold_latency_pages": cold_count,
            "utility_saturation_pages": sum(value >= 0.999 for value in utilities),
            "zero_element_pages": sum(
                int(outcome.get("element_count", 0) or 0) == 0 for outcome in outcomes
            ),
        }
        for row in rows:
            outcome = (row.get("outcomes") or {}).get(parser)
            if not outcome:
                continue
            if (
                float(outcome.get("text_quality", 0.0) or 0.0) >= 0.99
                and int(outcome.get("characters", 0) or 0) < 200
            ):
                diagnostics.append(
                    {
                        "type": "high_proxy_quality_with_tiny_text",
                        "parser": parser,
                        "file": Path(row["source_file"]).name,
                        "page": int(row["page_number"]),
                        "characters": int(outcome.get("characters", 0) or 0),
                    }
                )

    paired = {}
    for parser in parser_names:
        if parser == primary:
            continue
        deltas = []
        for row in rows:
            outcomes = row.get("outcomes") or {}
            if primary not in outcomes or parser not in outcomes:
                continue
            deltas.append(float(outcomes[parser]["utility"]) - float(outcomes[primary]["utility"]))
        paired[parser] = {
            "pages": len(deltas),
            "mean_utility_delta": round(statistics.mean(deltas), 6),
            "better_pages": sum(delta > 1e-9 for delta in deltas),
            "equal_pages": sum(abs(delta) <= 1e-9 for delta in deltas),
            "worse_pages": sum(delta < -1e-9 for delta in deltas),
            "median_latency_ratio_to_primary": round(
                (
                    parser_summary[parser]["warm_latency_ms_median"]
                    or parser_summary[parser]["latency_ms_median"]
                )
                / max(
                    1e-9,
                    parser_summary[primary]["warm_latency_ms_median"]
                    or parser_summary[primary]["latency_ms_median"],
                ),
                3,
            ),
        }

    subgroup_summary = {}
    for subgroup, predicate in {
        "scanned": lambda row: bool((row.get("subgroups") or {}).get("scanned")),
        "born_digital_or_rasterized": lambda row: not bool(
            (row.get("subgroups") or {}).get("scanned")
        ),
        "table_expected": lambda row: bool(
            (row.get("subgroups") or {}).get("table_heavy")
        ),
    }.items():
        selected = [row for row in rows if predicate(row)]
        subgroup_summary[subgroup] = {
            "pages": len(selected),
            "parsers": {
                parser: {
                    "utility_mean": round(
                        statistics.mean(
                            float(row["outcomes"][parser]["utility"])
                            for row in selected
                            if parser in row["outcomes"]
                        ),
                        6,
                    )
                    if any(parser in row["outcomes"] for row in selected)
                    else None,
                }
                for parser in parser_names
            },
        }

    allocated_preflight = []
    for row in rows:
        overhead = row.get("ingestion_overhead") or {}
        elapsed = overhead.get("structure_inspection_latency_ms")
        selected_pages = int(overhead.get("selected_pages_in_document_run") or 0)
        if elapsed is not None and selected_pages > 0:
            allocated_preflight.append(float(elapsed) / selected_pages)

    timing_summary = {
        "phase_labels_available": any(
            outcome.get("timing_phase")
            for row in rows
            for outcome in (row.get("outcomes") or {}).values()
        ),
        "allocated_preflight_ms_median": (
            round(statistics.median(allocated_preflight), 3)
            if allocated_preflight
            else None
        ),
        "allocated_preflight_ms_p95": (
            round(_percentile(allocated_preflight, 0.95), 3)
            if allocated_preflight
            else None
        ),
    }

    limitations = [
        "Purposive sample; no statistical inference or significance claim.",
        "Utility is an automatic repository proxy, not CER/TEDS/human preference.",
        "Detected language derives from the layout/OCR primary output and can fail on scans or broken fonts.",
    ]
    if not timing_summary["phase_labels_available"]:
        limitations.extend(
            [
                "Cold-start and warm-run timing are mixed in this first pilot.",
                "Structure-preflight wall time was not persisted in these rows.",
            ]
        )
    else:
        limitations.append(
            "Cold/warm labels are in-process observations on one machine, not hardware-independent cost estimates."
        )
    if primary != "pymupdf-native":
        limitations.append(
            "The selected primary may enable automatic OCR and is not a native-only baseline."
        )

    return {
        "status": "diagnostic_proxy_pilot_not_paper_evidence",
        "documents": len({str(row["document_id"]) for row in rows}),
        "pages": len(rows),
        "primary_parser": primary,
        "parsers": parser_summary,
        "paired_vs_primary": paired,
        "subgroups": subgroup_summary,
        "timing": timing_summary,
        "diagnostics": diagnostics,
        "limitations": limitations,
    }


def _markdown(report: dict[str, Any], input_path: Path) -> str:
    lines = [
        f"# PDF parser pilot: {input_path.stem}",
        "",
        "> Diagnostic proxy pilot only — not paper evidence and not a locked test result.",
        "",
        f"Input: `{input_path.as_posix()}`",
        f"Documents: **{report['documents']}**  ",
        f"Pages: **{report['pages']}**",
        "",
        "## Parser summary",
        "",
        "| Parser | Mean utility | Mean structure | Warm median ms | Warm p95 ms | Cold pages | Saturated pages | Zero-element pages |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for parser, values in report["parsers"].items():
        lines.append(
            f"| {parser} | {values['utility_mean']:.4f} | "
            f"{values['structure_quality_mean']:.4f} | "
            f"{values['warm_latency_ms_median'] if values['warm_latency_ms_median'] is not None else values['latency_ms_median']:.1f} | "
            f"{values['warm_latency_ms_p95'] if values['warm_latency_ms_p95'] is not None else values['latency_ms_p95']:.1f} | "
            f"{values['cold_latency_pages']} | {values['utility_saturation_pages']} | "
            f"{values['zero_element_pages']} |"
        )
    lines.extend(
        [
            "",
            "## Paired comparison with primary",
            "",
            "| Parser | Mean utility delta | Better | Equal | Worse | Median latency ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for parser, values in report["paired_vs_primary"].items():
        lines.append(
            f"| {parser} | {values['mean_utility_delta']:+.4f} | "
            f"{values['better_pages']} | {values['equal_pages']} | "
            f"{values['worse_pages']} | {values['median_latency_ratio_to_primary']:.2f}x |"
        )
    lines.extend(["", "## Timing protocol", ""])
    timing = report["timing"]
    if timing["allocated_preflight_ms_median"] is None:
        lines.append("- Structure-preflight timing is unavailable in these rows.")
    else:
        lines.append(
            f"- Allocated structure-preflight median: {timing['allocated_preflight_ms_median']:.1f} ms/page; "
            f"p95: {timing['allocated_preflight_ms_p95']:.1f} ms/page."
        )
    lines.append(
        "- Parser latency table uses warm observations when phase labels are available; cold-call counts are reported separately."
    )
    lines.extend(["", "## Proxy diagnostics", ""])
    if report["diagnostics"]:
        for item in report["diagnostics"]:
            lines.append(
                f"- `{item['parser']}` reports near-perfect text quality with only "
                f"{item['characters']} characters on `{item['file']}` page {item['page']}."
            )
    else:
        lines.append("- No tiny-text saturation case detected.")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {value}" for value in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a PDF parser pilot JSONL.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", required=True, type=Path)
    parser.add_argument("--primary", default="pymupdf4llm-layout")
    args = parser.parse_args()
    report = summarize(load_jsonl_rows(args.input, require_rows=True), args.primary)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.write_text(_markdown(report, args.input), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
