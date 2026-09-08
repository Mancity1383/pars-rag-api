"""Provider-neutral benchmark runner for the RAG pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.coverage import (  # noqa: E402
    PROFILES,
    analyze_coverage,
    validate_coverage,
)
from evaluation.dataset import load_dataset  # noqa: E402
from evaluation.evidence import validate_release_annotations  # noqa: E402
from evaluation.metrics import aggregate_metrics, evaluate_record  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    write_coverage,
    write_csv,
    write_manifest,
    write_markdown,
    write_svg,
)

RELEASE_MIN_THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_precision": 0.50,
    "context_recall": 0.90,
    "citation_precision": 0.80,
    "citation_recall": 0.85,
    "unanswerable_detection": 0.90,
    "numeric_grounding": 0.95,
    "identifier_grounding": 0.98,
    "noise_robustness": 0.85,
}
RELEASE_MAX_THRESHOLDS: dict[str, float] = {
    "latency_p95_ms": 15000.0,
}


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def _bounded_cosine(left: list[float], right: list[float]) -> float:
    return max(0.0, min(1.0, _cosine(left, right)))


def _calibrated_support(
    answer_context_cosine: float,
    reference_context_cosine: float,
) -> float | None:
    if reference_context_cosine <= 0:
        return None
    return min(1.0, answer_context_cosine / reference_context_cosine)


def _support_context(record: dict[str, Any]) -> str:
    """Use labelled relevant evidence so retrieval noise is scored separately."""
    contexts = list(record.get("retrieved_contexts", []))
    retrieved_chunk_ids = list(record.get("retrieved_chunk_ids", []))
    expected_chunk_ids = set(record.get("expected_chunk_ids", []))
    if (
        record.get("chunk_relevance_labeled")
        and expected_chunk_ids
        and len(contexts) == len(retrieved_chunk_ids)
    ):
        relevant = [
            context
            for context, chunk_id in zip(contexts, retrieved_chunk_ids)
            if chunk_id in expected_chunk_ids
        ]
        if relevant:
            return "\n\n".join(relevant)

    retrieved_sources = list(record.get("retrieved_sources", []))
    expected_sources = set(record.get("expected_sources", []))
    if expected_sources and len(contexts) == len(retrieved_sources):
        relevant = [
            context
            for context, source_id in zip(contexts, retrieved_sources)
            if source_id in expected_sources
        ]
        if relevant:
            return "\n\n".join(relevant)
    return "\n\n".join(contexts)


def add_local_embedding_metric(
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    """Use the configured Tooka model; never instantiate OpenAI embeddings."""
    from src.services.llm import openAI

    embeddings = openAI["embeddings"]
    texts: list[str] = []
    for record in records:
        texts.extend(
            [
                record["generated_answer"],
                record["reference_answer"],
                _support_context(record),
            ]
        )
    unique_texts = list(dict.fromkeys(text for text in texts if text.strip()))
    if not unique_texts:
        return
    embedded = embeddings.embed_documents(unique_texts)
    vector_by_text = dict(zip(unique_texts, embedded))

    for record, result in zip(records, results):
        answer = record["generated_answer"]
        reference = record["reference_answer"]
        context = _support_context(record)
        if not record.get("answerable", True):
            abstention_score = result.get("unanswerable_detection")
            result["local_embedding_similarity"] = None
            result["answer_semantic_similarity"] = None
            result["semantic_grounding"] = None
            result["answer_relevancy"] = abstention_score
            result["faithfulness"] = abstention_score
            continue
        if not answer:
            result["local_embedding_similarity"] = None
            result["semantic_grounding"] = None
            continue
        if reference:
            answer_similarity = _bounded_cosine(
                vector_by_text[answer],
                vector_by_text[reference],
            )
            result["local_embedding_similarity"] = answer_similarity
            result["answer_semantic_similarity"] = answer_similarity
            result["answer_relevancy"] = answer_similarity
        else:
            result["local_embedding_similarity"] = None
            result["answer_semantic_similarity"] = None
            result["answer_relevancy"] = None

        if context:
            answer_context_cosine = _bounded_cosine(
                vector_by_text[answer],
                vector_by_text[context],
            )
            result["answer_context_cosine"] = answer_context_cosine
            if reference:
                reference_context_cosine = _bounded_cosine(
                    vector_by_text[reference],
                    vector_by_text[context],
                )
                result["reference_context_cosine"] = reference_context_cosine
                semantic_grounding = _calibrated_support(
                    answer_context_cosine,
                    reference_context_cosine,
                )
                result["semantic_grounding"] = semantic_grounding
                if semantic_grounding is not None:
                    result["faithfulness"] = min(
                        semantic_grounding,
                        float(result["numeric_grounding"]),
                        float(result["identifier_grounding"]),
                    )
            else:
                result["reference_context_cosine"] = None
                result["semantic_grounding"] = None
                result["faithfulness"] = None
        else:
            result["answer_context_cosine"] = 0.0
            result["reference_context_cosine"] = None
            result["semantic_grounding"] = 0.0
            result["faithfulness"] = 0.0

    grouped: dict[str, dict[str, tuple[dict, dict]]] = {}
    for record, result in zip(records, results):
        if record.get("noise_group"):
            grouped.setdefault(record["noise_group"], {})[record["noise_variant"]] = (
                record,
                result,
            )
    for variants in grouped.values():
        clean = variants.get("clean")
        noisy = variants.get("noisy")
        if not clean or not noisy:
            continue
        clean_record, _ = clean
        noisy_record, noisy_result = noisy
        if clean_record["generated_answer"] and noisy_record["generated_answer"]:
            noisy_result["noise_answer_consistency_semantic"] = _bounded_cosine(
                vector_by_text[clean_record["generated_answer"]],
                vector_by_text[noisy_record["generated_answer"]],
            )


def _extract_json_object(value: str) -> dict[str, Any]:
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", value.strip())
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if not match:
        raise ValueError("LLM judge did not return a JSON object")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("LLM judge response must be a JSON object")
    return payload


def add_project_llm_judge(
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    """Opt-in judge using the project's single configured API and rate limiter."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.services.llm import openAI

    judge = openAI["chat_llm"]
    system = SystemMessage(
        content=(
            "You are a strict RAG evaluator. Score only the supplied material. "
            "Return one JSON object with numeric values from 0 to 1 for "
            "faithfulness and answer_relevancy. "
            "Do not add prose or markdown."
        )
    )
    for record, result in zip(records, results):
        payload = {
            "question": record["question"],
            "reference_answer": record["reference_answer"],
            "generated_answer": record["generated_answer"],
            "retrieved_contexts": record["retrieved_contexts"],
            "answerable": record["answerable"],
        }
        response = judge.invoke(
            [
                system,
                HumanMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                ),
            ]
        )
        judged = _extract_json_object(str(response.content))
        for name in ("faithfulness", "answer_relevancy"):
            value = float(judged[name])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"judge metric {name} is outside [0, 1]")
            result[f"llm_judge_{name}"] = value
            result[name] = value


def _quality_score(result: dict[str, Any]) -> float | None:
    values = []
    for preferred, fallback in (
        ("faithfulness", "lexical_grounding"),
        ("answer_relevancy", "lexical_answer_similarity"),
    ):
        value = result.get(preferred)
        if value is None:
            value = result.get(fallback)
        if isinstance(value, (int, float)):
            values.append(float(value))
    for exact_metric in ("numeric_grounding", "identifier_grounding"):
        value = result.get(exact_metric)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return sum(values) / len(values) if values else None


def add_noise_robustness(
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    """Score paired answer stability; retrieval precision is deliberately excluded."""
    grouped: dict[str, dict[str, tuple[dict, dict]]] = {}
    for record, result in zip(records, results):
        group = record.get("noise_group")
        if group:
            grouped.setdefault(group, {})[record["noise_variant"]] = (
                record,
                result,
            )

    from evaluation.metrics import token_f1

    for group, variants in grouped.items():
        clean = variants.get("clean")
        noisy = variants.get("noisy")
        if not clean or not noisy:
            raise ValueError(f"noise group {group!r} is incomplete")
        clean_record, clean_result = clean
        noisy_record, noisy_result = noisy
        clean_quality = _quality_score(clean_result)
        noisy_quality = _quality_score(noisy_result)
        if clean_quality is None or noisy_quality is None:
            retention = None
        elif clean_quality <= 0:
            retention = 1.0 if noisy_quality <= 0 else 0.0
        else:
            retention = min(1.0, noisy_quality / clean_quality)

        consistency = noisy_result.get("noise_answer_consistency_semantic")
        if consistency is None:
            consistency = token_f1(
                noisy_record["generated_answer"],
                clean_record["generated_answer"],
            )
        noisy_result["noise_quality_retention"] = retention
        noisy_result["noise_answer_consistency"] = consistency
        valid = [
            float(value)
            for value in (retention, consistency)
            if isinstance(value, (int, float))
        ]
        noisy_result["noise_robustness"] = min(valid) if valid else None


def parse_thresholds(values: list[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--fail-under values must use metric=score")
        name, raw_score = value.split("=", 1)
        score = float(raw_score)
        if not 0.0 <= score <= 1.0:
            raise ValueError("metric thresholds must be between 0 and 1")
        thresholds[name.strip()] = score
    return thresholds


def parse_max_thresholds(values: list[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--fail-over values must use metric=score")
        name, raw_score = value.split("=", 1)
        score = float(raw_score)
        if score < 0:
            raise ValueError("maximum metric thresholds cannot be negative")
        thresholds[name.strip()] = score
    return thresholds


def effective_thresholds(
    coverage_profile: str | None,
    minimum_values: list[str],
    maximum_values: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    minimums = dict(RELEASE_MIN_THRESHOLDS if coverage_profile == "release" else {})
    maximums = dict(RELEASE_MAX_THRESHOLDS if coverage_profile == "release" else {})
    minimums.update(parse_thresholds(minimum_values))
    maximums.update(parse_max_thresholds(maximum_values))
    return minimums, maximums


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={PROJECT_ROOT.as_posix()}",
                "rev-parse",
                "HEAD",
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return completed.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _manifest(
    args: argparse.Namespace,
    *,
    minimums: dict[str, float],
    maximums: dict[str, float],
    failures: list[str],
) -> dict[str, Any]:
    dataset_path = Path(args.dataset)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "gate": {
            "passed": not failures,
            "minimum_thresholds": minimums,
            "maximum_thresholds": maximums,
            "failures": failures,
        },
    }


def run(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, float]]:
    records = load_dataset(
        args.dataset,
        require_reference=args.require_reference,
    )
    if args.split:
        records = [record for record in records if record["split"] == args.split]
    if not records:
        raise ValueError("no benchmark records matched the requested split")

    coverage_profile = getattr(args, "coverage_profile", None)
    local_embeddings = bool(getattr(args, "local_embeddings", False))
    live_judge = bool(getattr(args, "live_judge", False))
    if coverage_profile == "release":
        if not getattr(args, "require_reference", False):
            raise ValueError("release evaluation requires --require-reference")
        if not (local_embeddings or live_judge):
            raise ValueError(
                "release evaluation requires --local-embeddings or --live-judge"
            )
        non_test = [record["id"] for record in records if record.get("split") != "test"]
        if non_test:
            raise ValueError(
                "release evaluation must use held-out records with split='test'; "
                f"found {len(non_test)} non-test record(s)"
            )
        validate_release_annotations(records)
    coverage = (
        validate_coverage(records, coverage_profile)
        if coverage_profile
        else analyze_coverage(records)
    )

    results = [evaluate_record(record, rank_k=args.rank_k) for record in records]
    if local_embeddings:
        add_local_embedding_metric(records, results)
    if live_judge:
        add_project_llm_judge(records, results)
    add_noise_robustness(records, results)
    aggregate = aggregate_metrics(results)

    minimums, maximums = effective_thresholds(
        coverage_profile,
        list(getattr(args, "fail_under", []) or []),
        list(getattr(args, "fail_over", []) or []),
    )
    failures = [
        f"{name}={aggregate.get(name, float('nan')):.4f} < {minimum:.4f}"
        for name, minimum in minimums.items()
        if name not in aggregate or aggregate[name] < minimum
    ]
    failures.extend(
        f"{name}={aggregate.get(name, float('nan')):.4f} > {maximum:.4f}"
        for name, maximum in maximums.items()
        if name not in aggregate or aggregate[name] > maximum
    )
    manifest = _manifest(
        args,
        minimums=minimums,
        maximums=maximums,
        failures=failures,
    )

    output_dir = Path(args.output_dir)
    write_csv(results, output_dir / "results.csv")
    write_markdown(
        aggregate,
        results,
        output_dir / "report.md",
        coverage=coverage,
        manifest=manifest,
    )
    write_svg(aggregate, output_dir / "summary.svg")
    write_coverage(coverage, output_dir / "coverage.json")
    write_manifest(manifest, output_dir / "manifest.json")

    if failures:
        raise RuntimeError("evaluation threshold failure: " + "; ".join(failures))
    return results, aggregate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "datasets" / "benchmark_smoke.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
    )
    parser.add_argument("--split", choices=("dev", "test"), default=None)
    parser.add_argument("--rank-k", type=int, default=10)
    parser.add_argument(
        "--coverage-profile",
        choices=tuple(PROFILES),
        help="fail when the dataset misses minimum/development/release coverage",
    )
    parser.add_argument("--require-reference", action="store_true")
    parser.add_argument(
        "--local-embeddings",
        action="store_true",
        help="add semantic similarity using the configured local Tooka model",
    )
    parser.add_argument(
        "--live-judge",
        action="store_true",
        help="call the project's configured LLM API as an optional judge",
    )
    parser.add_argument(
        "--fail-under",
        action="append",
        default=[],
        metavar="METRIC=SCORE",
    )
    parser.add_argument(
        "--fail-over",
        action="append",
        default=[],
        metavar="METRIC=SCORE",
        help="fail when a metric is greater than the supplied maximum",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results, aggregate = run(args)
    print(f"Evaluated {len(results)} records.")
    for name, value in sorted(aggregate.items()):
        print(f"{name}: {value:.4f}")
    print(f"Artifacts: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
