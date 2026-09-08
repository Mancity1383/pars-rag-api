"""Run a disposable, API-level PDF RAG question-answering smoke test.

The script creates an isolated project in the configured Oracle database,
uploads one real PDF through the FastAPI route, waits for ingestion, exercises
hybrid retrieval and the mandatory reranker, asks three grounded questions,
validates the returned claim-level citations, and deletes the temporary project.

This is deliberately a focused smoke test rather than a replacement for the
project's pytest suite.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from src.server import app  # noqa: E402


@dataclass(frozen=True)
class QuestionCase:
    question: str
    expected_pages: frozenset[int]
    answer_check: Callable[[str], bool]
    expectation: str


def _contains_all_numbers(answer: str, values: tuple[str, ...]) -> bool:
    return all(re.search(rf"(?<!\d){re.escape(value)}(?!\d)", answer) for value in values)


def _degrees_of_freedom_present(answer: str) -> bool:
    lowered = answer.casefold()
    concepts = (
        ("torsion", "pitch", "alpha", "α"),
        ("aileron", "beta", "β"),
        ("vertical deflection", "flexure", "plunge", "heave", " h "),
    )
    padded = f" {lowered} "
    return all(any(term in padded for term in group) for group in concepts)


def _methods_present(answer: str) -> bool:
    normalized = re.sub(r"[_‐-―]", "-", answer.casefold())
    has_k = bool(re.search(r"\bk\s*-?\s*method\b", normalized))
    has_p = bool(re.search(r"\bp\s*-?\s*method\b", normalized))
    has_assignment = (
        ("first" in normalized and "third" in normalized and "second" in normalized)
        or ("naca 496" in normalized and "naca 741" in normalized and "naca 685" in normalized)
    )
    return has_k and has_p and has_assignment


CASES = (
    QuestionCase(
        question="Which three NACA reports make up Theodorsen and Garrick's trilogy?",
        expected_pages=frozenset({1, 4, 5}),
        answer_check=lambda answer: _contains_all_numbers(answer, ("496", "685", "741")),
        expectation="The answer names NACA Reports 496, 685, and 741.",
    ),
    QuestionCase(
        question="What three degrees of freedom are addressed by the trilogy?",
        expected_pages=frozenset({1}),
        answer_check=_degrees_of_freedom_present,
        expectation="The answer identifies torsion, aileron deflection, and vertical flexure/deflection.",
    ),
    QuestionCase(
        question=(
            "Which modern flutter solution methods checked the recalculations in the "
            "three NASA Technical Papers, and which papers used each method?"
        ),
        expected_pages=frozenset({2, 4, 5}),
        answer_check=_methods_present,
        expectation="The first and third used the k-method; the second used the p-method.",
    ),
)


def _response_json(response: Any, operation: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"{operation} returned non-JSON HTTP {response.status_code}: {response.text[:500]}"
        ) from exc
    if response.status_code >= 400:
        raise RuntimeError(
            f"{operation} failed with HTTP {response.status_code}: "
            f"{json.dumps(payload, ensure_ascii=False, default=str)[:1000]}"
        )
    return payload


def _page_number(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _citation_checks(
    citations: list[dict[str, Any]],
    document_id: str,
    page_count: int,
) -> dict[str, bool]:
    pages = [_page_number(item.get("page")) for item in citations]
    spans = [
        span
        for citation in citations
        for span in citation.get("claim_spans", [])
        if isinstance(span, dict)
    ]
    semantic_scores_valid = bool(spans) and all(
        span.get("entailment") is not None
        and float(span["entailment"]) >= 0.0
        and span.get("contradiction") is not None
        and float(span["contradiction"]) >= 0.0
        for span in spans
    )
    return {
        "citations_returned": bool(citations),
        "citations_match_document": bool(citations)
        and all(str(item.get("document_id")) == document_id for item in citations),
        "citation_pages_valid": bool(pages)
        and all(page is not None and 1 <= page <= page_count for page in pages),
        "citation_evidence_present": bool(citations)
        and all(str(item.get("content") or "").strip() for item in citations),
        "claim_spans_returned": bool(spans),
        "semantic_scores_returned": semantic_scores_valid,
    }


def _retrieval_report(payload: dict[str, Any], expected_pages: frozenset[int]) -> dict[str, Any]:
    comparisons = payload.get("data") or []
    if not comparisons:
        return {"checks": {"retrieval_response": False}}
    result = comparisons[0]
    debug = result.get("debug") or {}
    snapshots = debug.get("snapshots") or {}
    retrieved = snapshots.get("retrieved") or []
    reranked = snapshots.get("reranked") or []
    final = snapshots.get("final") or []
    citations = result.get("citations") or []
    citation_pages = {
        page
        for item in citations
        if (page := _page_number(item.get("page"))) is not None
    }
    stages = debug.get("stages") or []
    retrieval_stage = next(
        (stage for stage in stages if stage.get("stage_id") == "retrieval"),
        {},
    )
    checks = {
        "retrieval_response": True,
        "hybrid_candidates_returned": bool(retrieved),
        "vector_scores_present": any(
            item.get("_vector_score") is not None or item.get("similarity") is not None
            for item in retrieved
        ),
        "bm25_scores_present": any(item.get("_bm25_score") is not None for item in retrieved),
        "rrf_scores_present": any(item.get("_rrf_score") is not None for item in retrieved),
        "mandatory_reranker_scored": bool(reranked)
        and all(item.get("_reranker_score") is not None for item in reranked),
        "final_context_returned": bool(final) and bool(result.get("texts")),
        "retrieval_citations_returned": bool(citations),
        "expected_source_page_recalled": bool(citation_pages & expected_pages),
        "local_bm25_configured": retrieval_stage.get("keyword_backend") == "local_bm25",
        "oracle_vector_search_configured": retrieval_stage.get("vector_backend")
        in {"oracle_exact", "oracle_hnsw"},
    }
    return {
        "checks": checks,
        "elapsed_ms": debug.get("elapsed_ms"),
        "candidate_count": len(retrieved),
        "reranked_count": len(reranked),
        "final_context_count": len(final),
        "citation_pages": sorted(citation_pages),
        "top_reranked": [
            {
                "page": item.get("page_number"),
                "reranker_score": item.get("_reranker_score"),
                "preview": str(item.get("content") or "")[:180],
            }
            for item in reranked[:3]
        ],
        "stage_timings_ms": {
            str(stage.get("stage_id")): stage.get("duration_ms") for stage in stages
        },
    }


def _wait_for_ingestion(
    client: TestClient,
    project_id: str,
    document_id: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_document: dict[str, Any] = {}
    while time.monotonic() < deadline:
        payload = _response_json(
            client.get(f"/api/projects/{project_id}/files"),
            "list project files",
        )
        last_document = next(
            (
                item
                for item in payload.get("data", [])
                if str(item.get("id")) == document_id
            ),
            {},
        )
        status = str(last_document.get("processing_status") or "").casefold()
        if status == "completed":
            return last_document
        if status == "failed":
            raise RuntimeError(
                "PDF ingestion failed: "
                + json.dumps(
                    last_document.get("processing_details"),
                    ensure_ascii=False,
                    default=str,
                )
            )
        time.sleep(2.0)
    raise TimeoutError(
        f"PDF ingestion did not complete within {timeout_seconds:.0f}s; "
        f"last status={last_document.get('processing_status')!r}"
    )


def run(pdf_path: Path, *, timeout_seconds: float, keep_project: bool) -> dict[str, Any]:
    started = time.perf_counter()
    page_count = len(PdfReader(str(pdf_path)).pages)
    project_id: str | None = None
    cleanup: dict[str, Any] = {"attempted": False, "succeeded": False}
    report: dict[str, Any] = {
        "status": "failed",
        "pdf": str(pdf_path.resolve()),
        "pdf_page_count": page_count,
        "questions": [],
        "checks": {},
    }

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            project_payload = _response_json(
                client.post(
                    "/api/projects/",
                    json={
                        "name": f"codex-pdf-rag-smoke-{int(time.time())}",
                        "description": "Disposable API-level PDF RAG validation project",
                    },
                ),
                "create project",
            )
            project_id = str(project_payload["data"]["id"])

            with pdf_path.open("rb") as stream:
                upload_payload = _response_json(
                    client.post(
                        f"/api/projects/{project_id}/files/upload",
                        files={"file": (pdf_path.name, stream, "application/pdf")},
                    ),
                    "upload PDF",
                )
            document_id = str(upload_payload["data"]["id"])
            document = _wait_for_ingestion(
                client,
                project_id,
                document_id,
                timeout_seconds,
            )
            chunks_payload = _response_json(
                client.get(
                    f"/api/projects/{project_id}/files/{document_id}/chunks"
                ),
                "list document chunks",
            )
            chunks = chunks_payload.get("data") or []
            chunk_pages = {
                page
                for item in chunks
                if (page := _page_number(item.get("page_number"))) is not None
            }
            report["ingestion"] = {
                "document_id": document_id,
                "status": document.get("processing_status"),
                "active_generation_id": document.get("active_generation_id"),
                "chunk_count": len(chunks),
                "chunk_pages": sorted(chunk_pages),
                "processing_details": document.get("processing_details"),
            }
            report["checks"].update(
                {
                    "ingestion_completed": document.get("processing_status") == "completed",
                    "active_generation_created": bool(document.get("active_generation_id")),
                    "searchable_chunks_created": bool(chunks),
                    "pdf_pages_covered_by_chunks": set(
                        range(1, page_count + 1)
                    ).issubset(chunk_pages),
                    "chunk_embeddings_persisted": bool(chunks)
                    and all(item.get("embedding") for item in chunks),
                }
            )

            chat_payload = _response_json(
                client.post(
                    "/api/chats/",
                    json={"title": "PDF RAG validation", "project_id": project_id},
                ),
                "create chat",
            )
            chat_id = str(chat_payload["data"]["id"])

            for case in CASES:
                retrieval_payload = _response_json(
                    client.post(
                        f"/api/projects/{project_id}/retrieval-playground",
                        json={
                            "query": case.question,
                            "configurations": [
                                {
                                    "name": "production-hybrid",
                                    "rag_strategy": "hybrid",
                                    "chunks_per_search": 30,
                                    "final_context_size": 8,
                                    "similarity_threshold": 0.3,
                                    "number_of_queries": 1,
                                    "reranking_enabled": True,
                                    "vector_weight": 0.7,
                                    "keyword_weight": 0.3,
                                    "source_priority_enabled": True,
                                    "vector_backend": "oracle_exact",
                                    "keyword_backend": "local_bm25",
                                }
                            ],
                        },
                    ),
                    "retrieval playground",
                )
                retrieval = _retrieval_report(retrieval_payload, case.expected_pages)

                answer_payload = _response_json(
                    client.post(
                        f"/api/projects/{project_id}/chats/{chat_id}/messages",
                        json={"content": case.question},
                    ),
                    "grounded answer generation",
                )
                ai_message = answer_payload["data"]["aiMessage"]
                answer = str(ai_message.get("content") or "").strip()
                citations = ai_message.get("citations") or []
                if not isinstance(citations, list):
                    citations = []
                citation_checks = _citation_checks(citations, document_id, page_count)
                answer_pages = {
                    page
                    for citation in citations
                    if (page := _page_number(citation.get("page"))) is not None
                }
                question_checks = {
                    **retrieval["checks"],
                    "answer_returned": bool(answer),
                    "answer_matches_reference": case.answer_check(answer),
                    "answer_cites_expected_page": bool(answer_pages & case.expected_pages),
                    **citation_checks,
                }
                report["questions"].append(
                    {
                        "question": case.question,
                        "reference_expectation": case.expectation,
                        "answer": answer,
                        "answer_citation_pages": sorted(answer_pages),
                        "citations": citations,
                        "retrieval": {
                            key: value for key, value in retrieval.items() if key != "checks"
                        },
                        "checks": question_checks,
                        "failed_checks": [
                            name for name, passed in question_checks.items() if not passed
                        ],
                    }
                )

            all_checks = list(report["checks"].values()) + [
                passed
                for question in report["questions"]
                for passed in question["checks"].values()
            ]
            report["check_summary"] = {
                "passed": sum(bool(item) for item in all_checks),
                "total": len(all_checks),
            }
            report["status"] = "passed" if all(all_checks) else "failed"

            if not keep_project:
                cleanup["attempted"] = True
                response = client.delete(f"/api/projects/{project_id}")
                cleanup["http_status"] = response.status_code
                cleanup["succeeded"] = response.status_code < 400
                if not cleanup["succeeded"]:
                    cleanup["error"] = response.text[:1000]
    except Exception as exc:  # noqa: BLE001 - the report must retain the failing stage
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if project_id and not keep_project and not cleanup["attempted"]:
            cleanup["attempted"] = True
            try:
                with TestClient(app, raise_server_exceptions=False) as cleanup_client:
                    response = cleanup_client.delete(f"/api/projects/{project_id}")
                cleanup["http_status"] = response.status_code
                cleanup["succeeded"] = response.status_code < 400
                if not cleanup["succeeded"]:
                    cleanup["error"] = response.text[:1000]
            except Exception as cleanup_error:  # noqa: BLE001
                cleanup["error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
        report["project_id"] = project_id
        report["cleanup"] = cleanup
        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        if cleanup["attempted"] and not cleanup["succeeded"]:
            report["status"] = "failed"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--report",
        type=Path,
        help="Optionally persist the final JSON report (including failures).",
    )
    parser.add_argument(
        "--keep-project",
        action="store_true",
        help="Keep the disposable Oracle project and uploaded copy for manual inspection.",
    )
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF does not exist: {args.pdf}")
    if args.pdf.suffix.casefold() != ".pdf":
        parser.error("The input must be a PDF file")
    report = run(
        args.pdf,
        timeout_seconds=max(30.0, args.timeout),
        keep_project=args.keep_project,
    )
    rendered_report = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered_report + "\n", encoding="utf-8")
    print(rendered_report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
