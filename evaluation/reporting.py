"""CSV, Markdown, and dependency-free SVG output for evaluation runs."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

_IDENTITY_FIELDS = {"id", "question", "question_type", "language", "split"}


def write_csv(results: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in results for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    return path


def _bar(value: float, width: int = 20) -> str:
    filled = max(0, min(width, round(value * width)))
    return "█" * filled + "░" * (width - filled)


def _format_metric(result: dict[str, Any], key: str) -> str:
    value = result.get(key)
    return "" if value is None else f"{float(value):.4f}"


def write_markdown(
    aggregate: dict[str, float],
    results: list[dict[str, Any]],
    path: Path,
    *,
    coverage: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
) -> Path:
    lines = [
        "# RAG Evaluation Report",
        "",
        f"Evaluated records: **{len(results)}**",
        "",
        "> Lexical scores are model-free regression signals. Faithfulness is "
        "reported only when semantic or judge-based evaluation is enabled.",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Score | Distribution |",
        "|---|---:|---|",
    ]
    for metric, value in sorted(aggregate.items()):
        lines.append(f"| `{metric}` | {value:.4f} | `{_bar(value)}` |")

    if manifest:
        gate = manifest.get("gate") or {}
        lines.extend(
            [
                "",
                "## Run provenance",
                "",
                f"- Timestamp (UTC): `{manifest.get('timestamp_utc', '')}`",
                f"- Dataset SHA-256: `{manifest.get('dataset_sha256', '')}`",
                f"- Git commit: `{manifest.get('git_commit', 'unknown')}`",
                f"- Python: `{manifest.get('python_version', '')}`",
                f"- Gate result: **{'PASS' if gate.get('passed') else 'FAIL'}**",
            ]
        )
        failures = gate.get("failures") or []
        if failures:
            lines.extend(["", "Gate failures:", ""])
            lines.extend(f"- {failure}" for failure in failures)

    if coverage:
        lines.extend(["", "## Dataset coverage", ""])
        for section_name in (
            "languages",
            "answerable",
            "document_types",
            "difficulties",
            "capabilities",
        ):
            lines.extend(
                [
                    f"### {section_name.replace('_', ' ').title()}",
                    "",
                    "| Value | Count | Ratio |",
                    "|---|---:|---:|",
                ]
            )
            for name, values in coverage.get(section_name, {}).items():
                lines.append(
                    f"| `{name}` | {values['count']} | {values['ratio']:.1%} |"
                )
            lines.append("")

    lines.extend(
        [
            "",
            "## Per-record results",
            "",
            "| ID | Type | Lexical grounding | Semantic grounding | Faithfulness | Context precision | Noise robustness |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for result in results:
        lines.append(
            "| {id} | {kind} | {lexical} | {semantic} | {faith} | {precision} | {noise} |".format(
                id=result.get("id", ""),
                kind=result.get("question_type", ""),
                lexical=_format_metric(result, "lexical_grounding"),
                semantic=_format_metric(result, "semantic_grounding"),
                faith=_format_metric(result, "faithfulness"),
                precision=_format_metric(result, "context_precision"),
                noise=_format_metric(result, "noise_robustness"),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_coverage(coverage: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def write_manifest(manifest: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def write_svg(aggregate: dict[str, float], path: Path) -> Path:
    metrics = [
        (name, value)
        for name, value in sorted(aggregate.items())
        if name not in _IDENTITY_FIELDS and 0.0 <= value <= 1.0
    ]
    row_height = 34
    width = 760
    height = 70 + row_height * max(1, len(metrics))
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#111827"/>',
        '<text x="24" y="34" fill="#f9fafb" font-size="20" '
        'font-family="Arial, sans-serif">RAG evaluation metrics</text>',
    ]
    for index, (name, value) in enumerate(metrics):
        y = 58 + index * row_height
        bar_width = max(0, min(480, round(value * 480)))
        parts.extend(
            [
                (
                    f'<text x="24" y="{y + 17}" fill="#d1d5db" font-size="13" '
                    f'font-family="Arial, sans-serif">{html.escape(name)}</text>'
                ),
                f'<rect x="215" y="{y}" width="480" height="20" rx="4" fill="#374151"/>',
                (
                    f'<rect x="215" y="{y}" width="{bar_width}" height="20" '
                    'rx="4" fill="#3b82f6"/>'
                ),
                (
                    f'<text x="705" y="{y + 16}" fill="#f9fafb" font-size="12" '
                    f'font-family="Arial, sans-serif">{value:.3f}</text>'
                ),
            ]
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
