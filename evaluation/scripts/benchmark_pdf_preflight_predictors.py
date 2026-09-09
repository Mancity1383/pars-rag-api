"""Benchmark pdf-inspector and GlyphRush under one page-routing contract.

Latency is measured end-to-end for each document. Routing safety is scored
against the accepted human page annotations. Under-routing (choosing a cheaper
parser than the human page requirements imply) costs four times as much as
over-routing because it can silently lose evidence, while over-routing mainly
costs compute.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.ingestion.pdf_layout_cascade import (
    CascadePreflightPredictor,
    SubprocessVisualLayoutDetector,
)
from src.rag.ingestion.pdf_preflight_predictor import (
    GlyphRushPredictor,
    PageRoute,
    PdfInspectorPredictor,
)

ROUTE_RANK = {
    PageRoute.NATIVE_FAST.value: 0,
    PageRoute.LAYOUT.value: 1,
    PageRoute.FALLBACK.value: 2,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _source_path(row: dict[str, Any]) -> Path:
    path = Path(str(row.get("source_file") or ""))
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _gold_oracle(row: dict[str, Any]) -> tuple[str, list[str]]:
    """Map human page requirements to the minimum safe parser class.

    This is a routing-safety label, not a claim that a particular parser's
    actual output is correct. Reference-based parser accuracy is evaluated
    separately.
    """
    gold = row.get("gold") or {}
    attributes = gold.get("page_attributes") or {}
    acquisition = str(attributes.get("acquisition") or "unknown")
    legibility = str(attributes.get("legibility") or "unknown")
    layouts = {str(value) for value in (attributes.get("layout") or [])}
    flags = {str(value) for value in (gold.get("quality_flags") or [])}
    reasons: list[str] = []

    if acquisition in {"scan", "hybrid"}:
        reasons.append(f"human_acquisition:{acquisition}")
    if legibility in {"partially_degraded", "illegible"}:
        reasons.append(f"human_legibility:{legibility}")
    if "illegible_region" in flags:
        reasons.append("human_flag:illegible_region")
    if reasons:
        return PageRoute.FALLBACK.value, reasons

    structural_layouts = {
        "figure_or_chart",
        "form",
        "mixed_rtl_ltr",
        "multi_column",
        "table_heavy",
    }
    matched_layouts = sorted(layouts & structural_layouts)
    if matched_layouts:
        reasons.extend(f"human_layout:{value}" for value in matched_layouts)
    if gold.get("tables"):
        reasons.append("human_table_annotation")
    if gold.get("figures"):
        reasons.append("human_figure_annotation")
    if reasons:
        return PageRoute.LAYOUT.value, reasons
    return PageRoute.NATIVE_FAST.value, ["human_native_simple_page"]


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def _evaluate_backend(
    name: str,
    predictor: Any,
    pdfs: list[Path],
    gold_rows: list[dict[str, Any]],
    runs: int,
) -> dict[str, Any]:
    durations: list[float] = []
    per_page_durations: list[float] = []
    errors: list[dict[str, str]] = []
    predictions: dict[str, Any] = {}
    route_counts: Counter[str] = Counter()

    # One bounded warm-up keeps first import / Windows loader cost out of the
    # steady-state number while every measured run still includes process
    # startup for the GlyphRush CLI adapter.
    if pdfs:
        warmup_pdfs = pdfs[:5] if name == "cascade-pp-doclayout-s" else pdfs[:1]
        for warmup_pdf in warmup_pdfs:
            try:
                warmed = predictor.predict(warmup_pdf)
            except Exception:  # noqa: BLE001 - benchmark records backend failures
                break
            if name != "cascade-pp-doclayout-s" or warmed.metadata.get(
                "visual_selected_pages"
            ):
                break

    for pdf in pdfs:
        result = None
        for run_index in range(runs):
            try:
                current = predictor.predict(pdf)
            except Exception as exc:  # noqa: BLE001 - benchmark isolation boundary
                errors.append(
                    {
                        "file": str(pdf),
                        "run": str(run_index + 1),
                        "error": str(exc),
                    }
                )
                result = None
                break
            durations.append(current.elapsed_ms)
            per_page_durations.append(current.elapsed_ms / current.page_count)
            result = current
        if result is not None:
            key = str(pdf.resolve()).casefold()
            predictions[key] = result
            route_counts.update(page.route.value for page in result.pages)

    confusion: Counter[str] = Counter()
    exact = 0
    under_routed = 0
    over_routed = 0
    weighted_loss = 0
    scored = 0
    misses: list[dict[str, Any]] = []
    for row in gold_rows:
        key = str(_source_path(row)).casefold()
        document = predictions.get(key)
        if document is None:
            continue
        page_number = int(row["source_page_number"])
        if not 1 <= page_number <= len(document.pages):
            continue
        predicted = document.pages[page_number - 1].route.value
        oracle, oracle_reasons = _gold_oracle(row)
        confusion[f"{oracle}->{predicted}"] += 1
        scored += 1
        difference = ROUTE_RANK[predicted] - ROUTE_RANK[oracle]
        if difference == 0:
            exact += 1
        elif difference < 0:
            under_routed += 1
            weighted_loss += 4 * abs(difference)
        else:
            over_routed += 1
            weighted_loss += difference
        if difference:
            misses.append(
                {
                    "file": Path(row["source_file"]).name,
                    "page_number": page_number,
                    "oracle": oracle,
                    "predicted": predicted,
                    "oracle_reasons": oracle_reasons,
                }
            )

    total_pages = sum(route_counts.values())
    visual_pages = sum(
        len(document.metadata.get("visual_selected_pages") or [])
        for document in predictions.values()
    )
    return {
        "backend": name,
        "documents": len(predictions),
        "pages": total_pages,
        "runs_per_document": runs,
        "errors": errors,
        "error_rate": len(errors) / max(1, len(pdfs) * runs),
        "route_counts": dict(sorted(route_counts.items())),
        "visual_pages": visual_pages,
        "visual_page_rate": round(visual_pages / total_pages, 6)
        if total_pages
        else 0.0,
        "latency": {
            "median_document_ms": round(statistics.median(durations), 3)
            if durations
            else None,
            "p95_document_ms": round(_percentile(durations, 0.95), 3)
            if durations
            else None,
            "median_ms_per_page": round(statistics.median(per_page_durations), 3)
            if per_page_durations
            else None,
            "p95_ms_per_page": round(_percentile(per_page_durations, 0.95), 3)
            if per_page_durations
            else None,
        },
        "routing_quality": {
            "label_source": "single_human_annotation_user_accepted",
            "scored_pages": scored,
            "exact": exact,
            "exact_accuracy": round(exact / scored, 6) if scored else None,
            "under_routed": under_routed,
            "over_routed": over_routed,
            "weighted_loss": weighted_loss,
            "mean_weighted_loss": round(weighted_loss / scored, 6)
            if scored
            else None,
            "confusion": dict(sorted(confusion.items())),
            "misses": misses,
        },
    }


def _select_winner(results: list[dict[str, Any]]) -> tuple[str, str]:
    eligible = [result for result in results if not result["errors"]]
    if not eligible:
        raise RuntimeError("No predictor completed the corpus without errors")
    if len(eligible) == 1:
        return eligible[0]["backend"], "only error-free backend"

    eligible.sort(
        key=lambda result: (
            result["routing_quality"]["weighted_loss"],
            result["latency"]["median_ms_per_page"],
        )
    )
    best, runner_up = eligible[0], eligible[1]
    loss_gap = (
        runner_up["routing_quality"]["weighted_loss"]
        - best["routing_quality"]["weighted_loss"]
    )
    if loss_gap > 1:
        return best["backend"], "lower cost-sensitive routing loss"

    fastest = min(
        eligible,
        key=lambda result: result["latency"]["median_ms_per_page"],
    )
    return (
        fastest["backend"],
        "routing losses were within one penalty point; lower median latency won",
    )


def _markdown(report: dict[str, Any]) -> str:
    gold_path = Path(str(report["gold"]))
    try:
        displayed_gold = gold_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        displayed_gold = gold_path.as_posix()
    lines = [
        "# گزارش canonical ارزیابی PDF preflight predictor",
        "",
        f"برنده: **{report['winner']}** — {report['winner_reason']}.",
        "",
        f"برچسب‌های Gold: `{displayed_gold}`",
        "",
        "| Backend | PDF | صفحه | صفحهٔ visual | Exact route | Under-route | Weighted loss | Median ms/page | P95 ms/page | خطا |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        quality = result["routing_quality"]
        latency = result["latency"]
        accuracy = quality["exact_accuracy"]
        lines.append(
            "| {backend} | {documents} | {pages} | {visual} | {accuracy} | {under} | "
            "{loss} | {median} | {p95} | {errors} |".format(
                backend=result["backend"],
                documents=result["documents"],
                pages=result["pages"],
                visual=result.get("visual_pages", 0),
                accuracy=f"{accuracy:.1%}" if accuracy is not None else "n/a",
                under=quality["under_routed"],
                loss=quality["weighted_loss"],
                median=latency["median_ms_per_page"],
                p95=latency["p95_ms_per_page"],
                errors=len(result["errors"]),
            )
        )
    lines.extend(
        [
            "",
            "## قانون انتخاب",
            "",
            (
                "هر سطح under-route چهار واحد و هر سطح over-route یک واحد "
                "جریمه دارد. کمترین loss برنده است؛ اگر اختلاف حداکثر یک "
                "واحد باشد، median latency کمتر برنده می‌شود."
            ),
            "",
            "## محدودیت علمی",
            "",
            (
                "route requirement از ۱۳ صفحهٔ هدفمند با یک annotation انسانی "
                "پذیرفته‌شده می‌آید. IAA موجود نیست، هیچ native_fast Gold در "
                "این نمونه نیست و این اعداد parser-output accuracy یا برآورد "
                "جمعیت PDFها نیستند."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "pars_ingest" / "raw",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation"
        / "annotation"
        / "pdf_parser_pilot_v1"
        / "gold"
        / "annotator_a.gold.jsonl",
    )
    parser.add_argument(
        "--glyphrush-bin",
        type=Path,
        default=PROJECT_ROOT
        / "tools"
        / "glyphrush"
        / "windows-x64"
        / "glyphrush.exe",
    )
    parser.add_argument(
        "--glyphrush-runtime-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--backends",
        default="pdf-inspector,glyphrush,cascade-pp-doclayout-s",
        help="Comma-separated predictors to run.",
    )
    parser.add_argument(
        "--visual-python",
        type=Path,
        default=PROJECT_ROOT.parent / ".venv-paddleocr" / "Scripts" / "python.exe",
    )
    parser.add_argument(
        "--visual-model-dir",
        type=Path,
        default=PROJECT_ROOT
        / "models"
        / "paddlex"
        / "official_models"
        / "PP-DocLayout-S",
    )
    parser.add_argument("--visual-device", default="gpu:0")
    parser.add_argument("--visual-threshold", type=float, default=0.35)
    parser.add_argument("--visual-max-pages", type=int, default=12)
    parser.add_argument("--visual-max-fraction", type=float, default=0.08)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation"
        / "results"
        / "pdf_preflight_predictor_benchmark.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation"
        / "results"
        / "pdf_preflight_predictor_benchmark.md",
    )
    args = parser.parse_args()

    pdfs = sorted(args.corpus.rglob("*.pdf"), key=lambda path: str(path).casefold())
    if not pdfs:
        raise SystemExit(f"No PDFs found under {args.corpus}")
    gold_rows = _read_jsonl(args.gold)
    requested_backends = {
        value.strip().lower() for value in args.backends.split(",") if value.strip()
    }
    known_backends = {
        "pdf-inspector",
        "glyphrush",
        "cascade-pp-doclayout-s",
    }
    unknown_backends = requested_backends - known_backends
    if unknown_backends:
        raise SystemExit(f"Unknown benchmark backends: {sorted(unknown_backends)}")

    glyphrush = GlyphRushPredictor(
        args.glyphrush_bin,
        extra_path=args.glyphrush_runtime_dir,
    )
    predictors = []
    if "pdf-inspector" in requested_backends:
        predictors.append(("pdf-inspector", PdfInspectorPredictor()))
    if "glyphrush" in requested_backends:
        predictors.append(("glyphrush", glyphrush))
    if "cascade-pp-doclayout-s" in requested_backends:
        visual = SubprocessVisualLayoutDetector(
            backend="pp-doclayout-s",
            python_executable=args.visual_python,
            worker_script=PROJECT_ROOT
            / "src"
            / "rag"
            / "ingestion"
            / "paddle_layout_worker.py",
            model_dir=args.visual_model_dir,
            model_name="PP-DocLayout-S",
            device=args.visual_device,
            threshold=args.visual_threshold,
            startup_timeout_seconds=180,
            request_timeout_seconds=180,
        )
        predictors.append(
            (
                "cascade-pp-doclayout-s",
                CascadePreflightPredictor(
                    glyphrush,
                    visual,
                    max_visual_pages=args.visual_max_pages,
                    max_visual_fraction=args.visual_max_fraction,
                ),
            )
        )
    results = [
        _evaluate_backend(name, predictor, pdfs, gold_rows, max(1, args.runs))
        for name, predictor in predictors
    ]
    winner, reason = _select_winner(results)
    report = {
        "schema_version": 3,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(args.corpus.resolve()),
        "gold": str(args.gold.resolve()),
        "winner": winner,
        "winner_reason": reason,
        "selection_policy": {
            "under_route_penalty_per_level": 4,
            "over_route_penalty_per_level": 1,
            "speed_tiebreak_loss_points": 1,
        },
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
