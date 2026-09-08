"""Collect an opt-in live RAG run into the canonical benchmark schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.dataset import save_dataset, validate_records  # noqa: E402
from evaluation.evidence import validate_live_evidence  # noqa: E402
from src.config.index import appConfig  # noqa: E402
from src.rag.retrieval.contextual_query import rewrite_query_from_history  # noqa: E402
from src.rag.retrieval.grounded_prompt import (  # noqa: E402
    prepare_prompt_and_invoke_llm_with_citations,
)
from src.rag.retrieval.index import retrieve_context  # noqa: E402
from src.rag.retrieval.project_data import get_project_settings  # noqa: E402
from src.services.llm import openAI  # noqa: E402
from src.services.oracle_db import get_connection, oracle  # noqa: E402


def _load_questions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        payload = payload.get("records", payload.get("questions", []))
    if not isinstance(payload, list):
        raise ValueError("questions file must contain a JSON array")
    records = []
    for index, item in enumerate(payload):
        if isinstance(item, str):
            records.append({"question": item})
        elif isinstance(item, dict) and item.get("question"):
            records.append(dict(item))
        else:
            raise ValueError(f"question record {index} is invalid")
    return records


def _citation_source(citation: Any) -> str:
    if not isinstance(citation, dict):
        return str(citation)
    for key in ("document_id", "filename", "chunk_id", "id"):
        if citation.get(key):
            return str(citation[key])
    return json.dumps(citation, ensure_ascii=False, sort_keys=True)


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _citation_chunk_ids(citations: list[Any]) -> list[str]:
    chunk_ids: list[str] = []
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        expanded = citation.get("chunk_ids") or []
        if expanded:
            chunk_ids.extend(str(value) for value in expanded if value)
        elif citation.get("chunk_id"):
            chunk_ids.append(str(citation["chunk_id"]))
    return _ordered_unique(chunk_ids)


def _resolve_evaluation_query(
    project_id: str,
    source: dict[str, Any],
    question: str,
) -> tuple[str, dict[str, Any]]:
    """Apply the production contextual rewrite when a benchmark supplies history."""
    history = source.get("chat_history") or []
    if not history:
        return question, {
            "rewrite_applied": False,
            "rewrite_reason": "no_history",
        }

    settings = get_project_settings(project_id, database=oracle)
    enabled = bool(
        source.get(
            "history_query_rewrite_enabled",
            settings.get("history_query_rewrite_enabled", False),
        )
    )
    result = rewrite_query_from_history(
        question,
        history,
        enabled=enabled,
        llm_registry=openAI,
        max_messages=int(settings.get("history_query_rewrite_max_messages", 6)),
        min_confidence=float(
            appConfig.get("history_query_rewrite_min_confidence", 0.6)
        ),
    )
    return result.effective_query, {
        "rewrite_applied": bool(result.applied),
        "rewrite_reason": result.reason,
        "rewrite_confidence": result.confidence,
        "original_query": result.original_query,
        "effective_query": result.effective_query,
    }


def collect_rag_data(
    project_id: str,
    question_records: list[dict[str, Any]],
    *,
    initial_records: list[dict[str, Any]] | None = None,
    progress_callback: Any = None,
) -> list[dict[str, Any]]:
    dataset = []
    resumed = {
        (str(record.get("id") or ""), str(record.get("question") or "")): record
        for record in (initial_records or [])
    }
    for index, source in enumerate(question_records, start=1):
        question = str(source["question"])
        resume_key = (str(source.get("id") or ""), question)
        if resume_key in resumed:
            print(f"[{index}/{len(question_records)}] resumed: {question}")
            dataset.append(resumed[resume_key])
            continue
        print(f"[{index}/{len(question_records)}] {question}")
        started = time.perf_counter()
        effective_query, rewrite_metadata = _resolve_evaluation_query(
            project_id,
            source,
            question,
        )
        texts, images, tables, citations = retrieve_context(project_id, effective_query)
        if texts or images or tables:
            answer, answer_citations = prepare_prompt_and_invoke_llm_with_citations(
                effective_query,
                texts,
                images,
                tables,
                citations,
                llm_registry=openAI,
                config=appConfig,
            )
        else:
            answer = "اطلاعاتی در این زمینه در مستندات ارائه‌شده یافت نشد."
            answer_citations = []
        latency_ms = (time.perf_counter() - started) * 1000.0

        contexts = [
            *texts,
            *(f"[TABLE]\n{table}" for table in tables),
        ]
        dataset.append(
            {
                "id": source.get("id", ""),
                "question": question,
                "reference_answer": source.get("reference_answer", ""),
                "generated_answer": answer,
                "retrieved_contexts": contexts,
                "expected_sources": source.get("expected_sources", []),
                "retrieved_sources": _ordered_unique(
                    [_citation_source(citation) for citation in citations]
                ),
                "expected_chunk_ids": source.get("expected_chunk_ids", []),
                "retrieved_chunk_ids": _citation_chunk_ids(citations),
                "expected_citations": source.get("expected_citations", []),
                "retrieved_citations": [
                    citation for citation in citations if isinstance(citation, dict)
                ],
                "answer_citations": [
                    citation
                    for citation in answer_citations
                    if isinstance(citation, dict)
                ],
                "question_type": source.get("question_type", "factoid"),
                "language": source.get("language", "unknown"),
                "answerable": source.get("answerable", True),
                "split": source.get("split", ""),
                "noise_group": source.get("noise_group", ""),
                "noise_variant": source.get("noise_variant", ""),
                "metadata": {
                    **(source.get("metadata") or {}),
                    "project_id": project_id,
                    "retrieved_image_count": len(images),
                    **rewrite_metadata,
                },
                "signals": {"latency_ms": latency_ms},
            }
        )
        if progress_callback is not None:
            progress_callback(dataset)
    return validate_records(dataset)


def _collection_signature(
    project_id: str,
    question_records: list[dict[str, Any]],
) -> str:
    payload = json.dumps(
        {"project_id": project_id, "records": question_records},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_checkpoint(path: Path, signature: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("signature") != signature:
        raise ValueError(
            f"checkpoint {path} belongs to different questions or project; "
            "use another --checkpoint path"
        )
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"checkpoint {path} has an invalid records payload")
    return [record for record in records if isinstance(record, dict)]


def _save_checkpoint(
    path: Path,
    signature: str,
    records: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"signature": signature, "records": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_lob(value: Any) -> Any:
    return value.read() if hasattr(value, "read") else value


def _fetch_current_evidence(
    project_id: str,
    chunk_ids: list[str],
) -> dict[str, dict[str, Any]]:
    if not chunk_ids:
        return {}
    binds: dict[str, Any] = {"project_id": str(project_id)}
    placeholders = []
    for index, chunk_id in enumerate(chunk_ids):
        name = f"chunk_id_{index}"
        binds[name] = str(chunk_id)
        placeholders.append(f":{name}")
    connection = get_connection()
    cursor = connection.cursor()
    try:
        cursor.execute(
            f"""
            SELECT c.id,
                   c.document_id,
                   c.generation_id,
                   c.revision,
                   c.parent_chunk_id,
                   c.section_id,
                   c.page_number,
                   c.type,
                   c.content,
                   NVL(c.is_enabled, 1),
                   d.active_generation_id
            FROM document_chunks c
            JOIN project_documents d ON d.id = c.document_id
            WHERE d.project_id = :project_id
              AND c.id IN ({', '.join(placeholders)})
            """,
            binds,
        )
        result = {}
        for row in cursor.fetchall():
            values = [_read_lob(value) for value in row]
            generation_id = str(values[2] or "")
            active_generation_id = str(values[10] or "")
            result[str(values[0])] = {
                "chunk_id": str(values[0]),
                "document_id": str(values[1]),
                "generation_id": generation_id,
                "revision": int(values[3] or 1),
                "parent_chunk_id": str(values[4] or ""),
                "section_id": str(values[5] or ""),
                "page": values[6],
                "chunk_type": str(values[7] or ""),
                "content": str(values[8] or ""),
                "is_active": bool(values[9]) and (
                    generation_id == active_generation_id
                    or (not generation_id and not active_generation_id)
                ),
            }
        return result
    finally:
        cursor.close()
        connection.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="resume file; defaults beside --output",
    )
    parser.add_argument(
        "--allow-legacy-evidence",
        action="store_true",
        help="allow old chunk-id-only Golden records (not recommended)",
    )
    parser.add_argument(
        "--allow-unreviewed-tables",
        action="store_true",
        help="allow table Golden records not marked metadata.human_reviewed=true",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    questions = _load_questions(args.questions)
    preflight = validate_live_evidence(
        args.project_id,
        questions,
        fetch_chunks=_fetch_current_evidence,
        allow_legacy=args.allow_legacy_evidence,
        allow_unreviewed_tables=args.allow_unreviewed_tables,
    )
    print(
        "Evidence preflight passed: "
        f"{preflight['record_count']} records, "
        f"{preflight['expected_chunk_count']} expected chunks"
    )
    checkpoint_path = args.checkpoint or args.output.with_suffix(".checkpoint.json")
    signature = _collection_signature(args.project_id, questions)
    resumed = _load_checkpoint(checkpoint_path, signature)
    if resumed:
        print(f"Resuming {len(resumed)}/{len(questions)} collected record(s)")
    records = collect_rag_data(
        args.project_id,
        questions,
        initial_records=resumed,
        progress_callback=lambda partial: _save_checkpoint(
            checkpoint_path,
            signature,
            partial,
        ),
    )
    save_dataset(records, args.output)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"Saved {len(records)} records to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
