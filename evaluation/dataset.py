"""Canonical benchmark schema and validation for RAG evaluation records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from src.utils.persian_normalizer import normalize_persian_text


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if not isinstance(value, Iterable) or isinstance(value, (dict, bytes)):
        return [str(value)]
    return [str(item) for item in value if str(item).strip()]


def _source_id(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("id", "source_id", "document_id", "filename", "name"):
            if value.get(key):
                return str(value[key])
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _citation(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"source": str(value)}
    page = value.get("page_number", value.get("page"))
    citation = {
        key: item
        for key, item in {
            "document_id": str(value.get("document_id") or ""),
            "filename": str(value.get("filename") or value.get("name") or ""),
            "page": str(page) if page not in (None, "") else "",
            "chunk_id": str(value.get("chunk_id") or value.get("id") or ""),
        }.items()
        if item
    }
    chunk_ids = value.get("chunk_ids") or []
    if chunk_ids:
        citation["chunk_ids"] = list(
            dict.fromkeys(str(chunk_id) for chunk_id in chunk_ids if chunk_id)
        )
    return citation


def _citations(values: Any) -> list[dict[str, Any]]:
    return [_citation(value) for value in values or []]


def canonicalize_record(record: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Migrate legacy RAGAS-shaped records into the project benchmark schema."""
    question = normalize_persian_text(str(record.get("question") or "")).strip()
    if not question:
        raise ValueError(f"benchmark record {index} has no question")

    reference_answer = normalize_persian_text(
        str(
            record.get("reference_answer")
            or record.get("ground_truth")
            or record.get("reference")
            or ""
        )
    ).strip()
    generated_answer = normalize_persian_text(
        str(record.get("generated_answer") or record.get("answer") or "")
    ).strip()
    retrieved_contexts = [
        normalize_persian_text(value).strip()
        for value in _as_text_list(
            record.get("retrieved_contexts", record.get("contexts")),
        )
        if normalize_persian_text(value).strip()
    ]
    expected_sources = [
        _source_id(value) for value in _as_text_list(record.get("expected_sources"))
    ]
    expected_chunk_ids = [
        _source_id(value) for value in _as_text_list(record.get("expected_chunk_ids"))
    ]
    raw_retrieved_sources = record.get(
        "retrieved_sources",
        record.get("citations"),
    )
    if isinstance(raw_retrieved_sources, list):
        retrieved_sources = [_source_id(value) for value in raw_retrieved_sources]
    else:
        retrieved_sources = [
            _source_id(value) for value in _as_text_list(raw_retrieved_sources)
        ]
    retrieved_chunk_ids = [
        _source_id(value) for value in _as_text_list(record.get("retrieved_chunk_ids"))
    ]
    expected_citations = _citations(record.get("expected_citations", []))
    retrieved_citations = _citations(
        record.get("retrieved_citations", record.get("citations", []))
    )
    answer_citations_labeled = bool(
        record.get(
            "answer_citations_labeled",
            "answer_citations" in record,
        )
    )
    answer_citations = _citations(record.get("answer_citations", []))
    chunk_relevance_labeled = (
        "expected_chunk_ids" in record or "retrieved_chunk_ids" in record
    )

    noise_group = str(record.get("noise_group") or "").strip()
    noise_variant = str(record.get("noise_variant") or "").strip().casefold()

    record_id = str(record.get("id") or "").strip()
    if not record_id:
        identity = f"{question}\0{noise_group}\0{noise_variant}"
        record_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]

    explicit_answerable = record.get("answerable")
    answerable = (
        bool(explicit_answerable)
        if explicit_answerable is not None
        else bool(reference_answer)
    )
    signals = dict(record.get("signals") or {})
    for key in (
        "ocr_reference",
        "ocr_prediction",
        "expected_table",
        "extracted_table",
        "expected_images",
        "detected_images",
        "base_retrieved_sources",
        "latency_ms",
    ):
        if key in record and key not in signals:
            signals[key] = record[key]

    return {
        "id": record_id,
        "question": question,
        "reference_answer": reference_answer,
        "generated_answer": generated_answer,
        "retrieved_contexts": retrieved_contexts,
        "expected_sources": expected_sources,
        "retrieved_sources": retrieved_sources,
        "expected_chunk_ids": expected_chunk_ids,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "expected_citations": expected_citations,
        "retrieved_citations": retrieved_citations,
        "answer_citations": answer_citations,
        "answer_citations_labeled": answer_citations_labeled,
        "chunk_relevance_labeled": chunk_relevance_labeled,
        "question_type": str(record.get("question_type") or "factoid"),
        "language": str(record.get("language") or "unknown"),
        "answerable": answerable,
        "split": str(record.get("split") or ""),
        "metadata": record.get("metadata") or {},
        "signals": signals,
        "noise_group": noise_group,
        "noise_variant": noise_variant,
    }


def validate_records(
    records: list[dict[str, Any]],
    *,
    require_reference: bool = False,
) -> list[dict[str, Any]]:
    canonical = [
        canonicalize_record(record, index) for index, record in enumerate(records)
    ]
    seen_questions: dict[str, int] = {}
    seen_ids: set[str] = set()
    noise_groups: dict[str, set[str]] = {}
    for index, record in enumerate(canonical):
        question_key = normalize_persian_text(record["question"]).casefold()
        if question_key in seen_questions:
            first = seen_questions[question_key]
            previous = canonical[first]
            is_valid_noise_pair = (
                bool(record["noise_group"])
                and record["noise_group"] == previous["noise_group"]
                and record["noise_variant"] != previous["noise_variant"]
                and {
                    record["noise_variant"],
                    previous["noise_variant"],
                }
                <= {"clean", "noisy"}
            )
            if not is_valid_noise_pair:
                raise ValueError(
                    f"duplicate benchmark question at records {first} and {index}"
                )
        seen_questions[question_key] = index
        if record["id"] in seen_ids:
            raise ValueError(f"duplicate benchmark id: {record['id']}")
        seen_ids.add(record["id"])

        if bool(record["noise_group"]) != bool(record["noise_variant"]):
            raise ValueError(
                f"record {record['id']} must define both noise_group and noise_variant"
            )
        if record["noise_variant"] and record["noise_variant"] not in {
            "clean",
            "noisy",
        }:
            raise ValueError(f"record {record['id']} has invalid noise_variant")
        if record["noise_group"]:
            noise_groups.setdefault(record["noise_group"], set()).add(
                record["noise_variant"]
            )

        if (
            require_reference
            and record["answerable"]
            and not record["reference_answer"]
        ):
            raise ValueError(
                f"answerable record {record['id']} has no reference_answer"
            )
    incomplete_groups = {
        group: variants
        for group, variants in noise_groups.items()
        if variants != {"clean", "noisy"}
    }
    if incomplete_groups:
        raise ValueError(
            "noise groups require exactly one clean and one noisy variant: "
            f"{incomplete_groups}"
        )
    return canonical


def load_dataset(
    path: str | Path,
    *,
    require_reference: bool = False,
) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    if dataset_path.suffix.casefold() == ".jsonl":
        records = [
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
        records = payload.get("records", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("benchmark dataset must be a JSON array or JSONL records")
    return validate_records(records, require_reference=require_reference)


def save_dataset(records: list[dict[str, Any]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path
