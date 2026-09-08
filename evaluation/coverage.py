"""Coverage profiles for development and release-grade RAG benchmarks."""

from __future__ import annotations

from collections import Counter
from typing import Any

PROFILES: dict[str, dict[str, Any]] = {
    "minimum": {
        "min_records": 50,
        "languages": {"fa": 0.25, "en": 0.25},
        "answerable": {"false": 0.08},
        "document_types": {"pdf": 0.05, "docx": 0.05, "xlsx": 0.05},
        "capabilities": {
            "multi_step": 0.05,
            "comparison": 0.05,
            "multi_source": 0.05,
            "citation": 0.05,
            "hard_retrieval": 0.05,
            "noise": 0.05,
            "table": 0.05,
        },
    },
    "development": {
        "min_records": 100,
        "languages": {"fa": 0.35, "en": 0.35},
        "answerable": {"false": 0.10},
        "document_types": {"pdf": 0.10, "docx": 0.08, "xlsx": 0.10},
        "capabilities": {
            "multi_step": 0.10,
            "comparison": 0.10,
            "multi_source": 0.10,
            "citation": 0.10,
            "hard_retrieval": 0.10,
            "noise": 0.10,
            "typo": 0.05,
            "table": 0.10,
        },
    },
    "release": {
        "min_records": 300,
        "languages": {"fa": 0.40, "en": 0.40},
        "answerable": {"false": 0.12},
        "document_types": {"pdf": 0.12, "docx": 0.10, "xlsx": 0.12},
        "capabilities": {
            "multi_step": 0.12,
            "comparison": 0.12,
            "multi_source": 0.12,
            "citation": 0.15,
            "hard_retrieval": 0.12,
            "noise": 0.10,
            "typo": 0.08,
            "table": 0.12,
        },
    },
}


def analyze_coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    languages = Counter(str(item.get("language") or "unknown") for item in records)
    answerable = Counter(
        str(bool(item.get("answerable", True))).casefold() for item in records
    )
    document_types: Counter[str] = Counter()
    capabilities: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    for record in records:
        metadata = record.get("metadata") or {}
        document_types[str(metadata.get("document_type") or "unknown").casefold()] += 1
        difficulties[str(metadata.get("difficulty") or "unknown").casefold()] += 1
        tags = set(metadata.get("capabilities") or [])
        question_type = str(record.get("question_type") or "factoid").casefold()
        tags.add(question_type)
        content_types = {
            str(value).casefold() for value in metadata.get("content_types", [])
        }
        if (
            metadata.get("contains_table")
            or "table" in content_types
            or question_type in {"table", "table_reasoning"}
        ):
            tags.add("table")
        if record.get("noise_group"):
            tags.add("noise")
        if len(record.get("expected_sources") or []) > 1:
            tags.add("multi_source")
        if record.get("expected_citations"):
            tags.add("citation")
        for tag in tags:
            capabilities[str(tag).casefold()] += 1

    def section(counter: Counter[str]) -> dict[str, dict[str, float | int]]:
        return {
            key: {"count": count, "ratio": count / total if total else 0.0}
            for key, count in sorted(counter.items())
        }

    return {
        "total_records": total,
        "languages": section(languages),
        "answerable": section(answerable),
        "document_types": section(document_types),
        "difficulties": section(difficulties),
        "capabilities": section(capabilities),
    }


def validate_coverage(records: list[dict[str, Any]], profile: str) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown coverage profile: {profile}")
    report = analyze_coverage(records)
    requirements = PROFILES[profile]
    failures = []
    if len(records) < requirements["min_records"]:
        failures.append(f"records={len(records)} < {requirements['min_records']}")
    for section_name in ("languages", "answerable", "document_types", "capabilities"):
        actual = report[section_name]
        for key, minimum in requirements[section_name].items():
            ratio = float(actual.get(key, {}).get("ratio", 0.0))
            if ratio < minimum:
                failures.append(f"{section_name}.{key}={ratio:.3f} < {minimum:.3f}")
    if failures:
        raise ValueError(
            f"benchmark does not satisfy {profile!r} coverage: " + "; ".join(failures)
        )
    return report
