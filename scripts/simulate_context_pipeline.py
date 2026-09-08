"""Deterministic end-to-end simulation of the production Context pipeline.

This script intentionally avoids Oracle and external model calls. It exercises
the same production functions for budgeting, context assembly, multimodal prompt
construction, provider invocation, and fail-closed citation verification.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

# Make direct execution (``python scripts/simulate_context_pipeline.py``)
# behave like module execution from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retrieval.context_budget import apply_context_token_budget  # noqa: E402
from src.rag.retrieval.context_builder import (  # noqa: E402
    build_context_from_retrieved_chunks,
)
from src.rag.retrieval.context_policy import (  # noqa: E402
    fusion_weights,
    similarity_threshold,
)
from src.rag.retrieval.grounded_prompt import (
    _bounded_provider_images,
    _response_text,
    build_grounded_messages,
    parse_grounded_response,
    prepare_prompt_and_invoke_llm_with_citations,
)
from src.rag.retrieval.local_search import rank_vector_chunks  # noqa: E402


class _FilenameQuery:
    def __init__(self, filenames: dict[str, str]):
        self._filenames = filenames
        self._ids: list[str] = []

    def select(self, _columns: str):
        return self

    def in_(self, _column: str, values):
        self._ids = [str(value) for value in values]
        return self

    def execute(self):
        return SimpleNamespace(
            data=[
                {"id": document_id, "filename": self._filenames[document_id]}
                for document_id in self._ids
                if document_id in self._filenames
            ]
        )


class _Database:
    def __init__(self, filenames: dict[str, str]):
        self._filenames = filenames

    def table(self, name: str):
        if name != "project_documents":
            raise AssertionError(f"Unexpected table: {name}")
        return _FilenameQuery(self._filenames)


class _FakeGroundedLLM:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.response)


def _synthetic_chunks() -> list[dict]:
    table = {
        "headers": ["شناسه", "مقدار"],
        "rows": [["A-17", "42"]],
    }
    return [
        {
            "id": "fa-table-p2",
            "document_id": "doc-fa",
            "page_number": 2,
            "type": ["text"],
            "content": "خلاصه نتایج اندازه‌گیری فارسی بدون برعکس‌شدن متن.",
            "_retrieval_rank": 0,
            "original_content": {
                "tables": [table],
                "images": [
                    "data:image/png;base64,YWJj",
                    "data:image/png;base64,YWJj",
                ],
            },
        },
        {
            "id": "en-text-p5",
            "document_id": "doc-en",
            "page_number": 5,
            "type": ["text"],
            "content": "Inspection pressure is 12 bar.",
            "_retrieval_rank": 1,
            "original_content": {},
        },
        {
            "id": "same-table-other-source",
            "document_id": "doc-copy",
            "page_number": 9,
            "type": ["text"],
            "content": "A separately sourced copy of the measurement table.",
            "_retrieval_rank": 2,
            "original_content": {
                "tables": [table],
                "images": ["data:image/png;base64,YWJj"],
            },
        },
    ]


def _run_budget_stress(cases: int = 250) -> dict:
    """Property-style stress run against the production budget selector."""
    rng = random.Random(1403)
    failures: list[dict] = []
    for case_number in range(cases):
        chunk_count = rng.randint(1, 24)
        max_chunks = rng.randint(1, chunk_count)
        token_budget = rng.randint(8, 400)
        chunks = [
            {
                "id": f"case-{case_number}-chunk-{position}",
                "content": rng.choice(["الف", "ب", "A", "متن فارسی "])
                * rng.randint(1, 320),
                "_retrieval_rank": rng.randint(0, 30),
                "original_content": (
                    {"tables": [{"headers": ["ستون"], "rows": [[position]]}]}
                    if rng.random() < 0.25
                    else {}
                ),
            }
            for position in range(chunk_count)
        ]
        selected = apply_context_token_budget(
            chunks,
            max_total_chunks=max_chunks,
            token_budget=token_budget,
        )
        total_tokens = sum(item["_context_token_count"] for item in selected)
        selected_positions = [chunks.index(item) for item in selected]
        valid = (
            total_tokens <= token_budget
            and len(selected) <= max_chunks
            and selected_positions == sorted(selected_positions)
            and all(item["_context_token_count"] > 0 for item in selected)
        )
        if not valid:
            failures.append(
                {
                    "case": case_number,
                    "budget": token_budget,
                    "total_tokens": total_tokens,
                    "max_chunks": max_chunks,
                    "selected": len(selected),
                    "positions": selected_positions,
                }
            )
            break
    return {"passed": not failures, "cases": cases, "failures": failures}


def _run_provenance_stress(source_count: int = 20) -> dict:
    """Ensure identical table payloads from distinct PDFs are never collapsed."""
    table = {"headers": ["id", "value"], "rows": [["X-1", "7"]]}
    chunks = [
        {
            "id": f"provenance-{index}",
            "document_id": f"doc-{index}",
            "page_number": index + 1,
            "content": f"Evidence from source {index}",
            "original_content": {"tables": [table]},
        }
        for index in range(source_count)
    ]
    _, _, tables, citations = build_context_from_retrieved_chunks(
        chunks,
        database=_Database(
            {f"doc-{index}": f"source-{index}.pdf" for index in range(source_count)}
        ),
    )
    source_headers = [item.split("\n", 1)[0] for item in tables]
    return {
        "passed": len(tables) == source_count
        and len(citations) == source_count
        and len(set(source_headers)) == source_count,
        "sources": source_count,
        "tables": len(tables),
        "citations": len(citations),
    }


def run_simulation() -> dict:
    chunks = _synthetic_chunks()
    texts, images, tables, citations = build_context_from_retrieved_chunks(
        chunks,
        database=_Database(
            {
                "doc-fa": "گزارش;اصلی\n1403.pdf",
                "doc-en": "inspection.pdf",
                "doc-copy": "copy.pdf",
            }
        ),
    )

    original_query = "مقدار شناسه A-17 چقدر است؟"
    resolved_query = "مقدار ثبت‌شده برای شناسه A-17 در جدول چیست؟"
    preview_messages = build_grounded_messages(
        original_query,
        texts,
        images,
        tables,
        require_source_attribution=True,
        retrieval_query=resolved_query,
    )
    # HumanMessage content is a list of multimodal blocks in this scenario.
    # Inspect exactly the text the provider receives instead of the model repr.
    preview_text = _response_text(preview_messages[1].content)

    llm = _FakeGroundedLLM(
        "مقدار شناسه A-17 برابر 42 است. <used_sources>S1</used_sources>"
    )
    answer, used_citations = prepare_prompt_and_invoke_llm_with_citations(
        original_query,
        texts,
        images,
        tables,
        citations,
        llm_registry={"chat_llm": llm},
        config={
            "llm_multimodal_enabled": True,
            "llm_max_context_images": 1,
            "llm_max_context_image_bytes": 10,
        },
        retrieval_query=resolved_query,
    )

    _, hallucinated_citations = parse_grounded_response(
        "مقدار شناسه A-17 برابر 99 است. <used_sources>S1</used_sources>",
        citations,
    )

    oversized = {
        "id": "oversized",
        "content": "ب" * 600,
        "_retrieval_rank": 0,
        "original_content": {},
    }
    fitting = {
        "id": "fitting",
        "content": "شاهد کوتاه",
        "_retrieval_rank": 1,
        "original_content": {},
    }
    budgeted = apply_context_token_budget(
        [oversized, fitting],
        max_total_chunks=2,
        token_budget=160,
    )

    vector_ranked = rank_vector_chunks(
        [
            {"id": "strong", "content": "strong", "embedding": [1.0, 0.0]},
            {"id": "weak", "content": "weak", "embedding": [0.1, 0.995]},
        ],
        [1.0, 0.0],
        limit=10,
        threshold=0.5,
    )

    guarded_images = _bounded_provider_images(
        [
            "data:text/html;base64,YWJj",
            "https://example.com/not-allowed.png",
            "data:image/png;base64,YWJj",
            "data:image/png;base64,YWJjZGVm",
        ],
        max_images=2,
        max_image_bytes=3,
    )
    budget_stress = _run_budget_stress()
    provenance_stress = _run_provenance_stress()

    checks = {
        "persian_text_order_preserved": "فارسی بدون برعکس‌شدن متن" in preview_text,
        "original_query_preserved": original_query in preview_text,
        "resolved_query_preserved": resolved_query in preview_text,
        "table_source_provenance_present": all(
            table.startswith("[SOURCE S") for table in tables
        ),
        "same_table_different_sources_preserved": len(tables) == 2,
        "image_deduplicated": images == ["data:image/png;base64,YWJj"],
        "image_source_mapping_present": any("[IMAGE 1]" in text for text in texts),
        "same_image_cross_source_mapping_preserved": sum(
            "[IMAGE 1]" in text for text in texts
        )
        == 2,
        "filename_metadata_sanitized": "گزارش,اصلی 1403.pdf" in preview_text,
        "grounded_answer_verified": answer.endswith("42 است.")
        and [item["source_id"] for item in used_citations] == ["S1"],
        "hallucinated_number_rejected": hallucinated_citations == [],
        "oversized_context_skipped": [item["id"] for item in budgeted] == ["fitting"],
        "budget_never_exceeded": sum(item["_context_token_count"] for item in budgeted)
        <= 160,
        "similarity_threshold_applied": [item["id"] for item in vector_ranked]
        == ["strong"],
        "threshold_clamped": similarity_threshold({"similarity_threshold": 2}) == 1.0,
        "explicit_zero_fusion_weight_preserved": fusion_weights(
            original_query,
            {"vector_weight": 0, "keyword_weight": 1},
        )
        == (0.0, 1.0),
        "unsafe_or_oversized_images_rejected": guarded_images
        == ["data:image/png;base64,YWJj"],
        "provider_called_once": len(llm.calls) == 1,
        "budget_stress_250_cases": budget_stress["passed"],
        "provenance_stress_20_sources": provenance_stress["passed"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "failed",
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "failed_checks": failed,
        "context_counts": {
            "texts": len(texts),
            "tables": len(tables),
            "images": len(images),
            "citations": len(citations),
        },
        "stress": {
            "budget": budget_stress,
            "provenance": provenance_stress,
        },
        "checks": checks,
    }


def main() -> int:
    report = run_simulation()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
