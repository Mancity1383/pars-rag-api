"""Run a database-free smoke test through the real local PDF RAG components.

This is intentionally not a pytest test and does not replace the test suite. It
uses a real PDF plus the configured production parser, embedding model, bm25s,
reranker, context builder and multilingual citation NLI model.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.config.index import appConfig  # noqa: E402
from src.rag.ingestion.ingestion_pipeline_support import (  # noqa: E402
    chunk_elements_by_title,
)
from src.rag.ingestion.utils import (  # noqa: E402
    analyze_elements,
    partition_document,
    separate_content_types,
)
from src.rag.retrieval.citation_nli import get_citation_nli_scorer  # noqa: E402
from src.rag.retrieval.citation_verifier import (  # noqa: E402
    verify_answer_citations,
)
from src.rag.retrieval.context_budget import (  # noqa: E402
    apply_context_token_budget,
)
from src.rag.retrieval.context_builder import (  # noqa: E402
    build_context_from_retrieved_chunks,
)
from src.rag.retrieval.fusion import rrf_rank_and_fuse  # noqa: E402
from src.rag.retrieval.local_search import (  # noqa: E402
    rank_keyword_chunks,
    rank_vector_chunks,
)
from src.rag.retrieval.reranker import rerank_chunks  # noqa: E402
from src.services.llm import openAI  # noqa: E402


def _record(chunk: Any, index: int, filename: str) -> dict[str, Any]:
    metadata = getattr(chunk, "metadata", None)
    content = separate_content_types(chunk)
    section_path = getattr(metadata, "section_path", None)
    if isinstance(section_path, list):
        section_path = " > ".join(str(item) for item in section_path if item)
    return {
        "id": f"smoke-chunk-{index}",
        "document_id": "smoke-document",
        "chunk_index": index,
        "page_number": getattr(metadata, "page_number", None) or 1,
        "content": str(getattr(chunk, "text", "") or ""),
        "section_path": section_path,
        "type": content["types"],
        "is_enabled": True,
        "original_content": {
            "text": str(getattr(chunk, "text", "") or ""),
            "tables": content["tables"],
            "images": content["images"],
            "captions": content["captions"],
            "section_title": getattr(metadata, "section_title", None),
            "filename": filename,
        },
    }


def _exact_sentence(evidence: str) -> str:
    for match in re.finditer(r"[^.?!\n]{35,260}[.?!]", evidence):
        sentence = match.group(0).strip()
        if len(re.findall(r"[A-Za-z]{3,}", sentence)) >= 5:
            return sentence
    for raw_line in evidence.splitlines():
        line = raw_line.strip()
        if len(line) >= 35:
            return line[: min(220, len(line))]
    raw = evidence.strip()
    if len(raw) < 35:
        raise RuntimeError("Top citation did not contain a verifiable sentence")
    return raw[: min(220, len(raw))]


def run(pdf_path: Path, query: str) -> dict[str, Any]:
    total_started = time.perf_counter()
    started = time.perf_counter()
    elements = partition_document(str(pdf_path), "pdf")
    parsing_seconds = time.perf_counter() - started
    element_summary = analyze_elements(elements)

    started = time.perf_counter()
    chunks, chunk_metrics = chunk_elements_by_title(elements)
    chunking_seconds = time.perf_counter() - started
    records = [_record(chunk, index, pdf_path.name) for index, chunk in enumerate(chunks)]
    if not records:
        raise RuntimeError("Production chunker returned no searchable chunks")

    embeddings = openAI["embeddings"]
    started = time.perf_counter()
    document_embeddings = embeddings.embed_documents(
        [str(record["content"]) for record in records]
    )
    query_embedding = embeddings.embed_query(query)
    embedding_seconds = time.perf_counter() - started
    for record, embedding in zip(records, document_embeddings, strict=True):
        record["embedding"] = embedding

    vector = rank_vector_chunks(records, query_embedding, limit=12, threshold=-1.0)
    keyword_first = rank_keyword_chunks(
        records,
        query,
        limit=12,
        cache_namespace="real-pdf-smoke",
    )
    keyword_second = rank_keyword_chunks(
        records,
        query,
        limit=12,
        cache_namespace="real-pdf-smoke",
    )
    fused = rrf_rank_and_fuse([vector, keyword_first], weights=[0.7, 0.3])

    started = time.perf_counter()
    reranked = rerank_chunks(query, fused[:12], 8)
    reranking_seconds = time.perf_counter() - started
    selected = apply_context_token_budget(
        reranked,
        max_total_chunks=8,
        token_budget=4096,
        framing_token_reserve=appConfig["final_context_chunk_overhead_tokens"],
        image_token_reserve=appConfig["final_context_image_overhead_tokens"],
        safety_factor=appConfig["context_token_safety_factor"],
    )
    texts, images, tables, citations = build_context_from_retrieved_chunks(
        selected,
        database=None,
    )

    citation = next(
        (item for item in citations if str(item.get("content") or "").strip()),
        None,
    )
    if citation is None:
        raise RuntimeError("Context builder returned no citation evidence")
    claim = _exact_sentence(str(citation["content"]))
    source_id = str(citation["source_id"])
    verification = verify_answer_citations(
        claim,
        citations,
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": source_id, "quote": claim}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=get_citation_nli_scorer(appConfig),
        semantic_required=True,
        entailment_threshold=appConfig["citation_nli_entailment_threshold"],
        contradiction_threshold=appConfig["citation_nli_contradiction_threshold"],
        semantic_margin=appConfig["citation_nli_margin"],
    )

    pages = {
        int(getattr(getattr(element, "metadata", None), "page_number", 0) or 0)
        for element in elements
    }
    page_count = 0
    import fitz

    with fitz.open(pdf_path) as document:
        page_count = len(document)

    checks = {
        "parser_quality": element_summary["quality_score"] >= 0.9,
        "all_pages_covered": set(range(1, page_count + 1)).issubset(pages),
        "chunks_created": len(records) > 0,
        "embedding_dimension": bool(document_embeddings)
        and len(document_embeddings[0]) == appConfig["embedding_dimension"],
        "vector_results": bool(vector)
        and all(math.isfinite(float(item["similarity"])) for item in vector),
        "bm25s_used": bool(keyword_first)
        and keyword_first[0].get("_keyword_engine") == "bm25s_built",
        "bm25s_cache_hit": bool(keyword_second)
        and keyword_second[0].get("_keyword_engine") == "bm25s_cached",
        "fusion_results": bool(fused),
        "reranker_scores": bool(reranked)
        and all(item.get("_reranker_score") is not None for item in reranked),
        "context_within_budget": bool(selected)
        and sum(int(item.get("_context_token_count", 0)) for item in selected) <= 4096,
        "context_citations": bool(texts) and bool(citations),
        "strict_citation_verified": verification.verified
        and bool(verification.claim_support),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "failed",
        "pdf": str(pdf_path.resolve()),
        "query": query,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "failed_checks": failed,
        "timing_seconds": {
            "parsing": round(parsing_seconds, 3),
            "chunking": round(chunking_seconds, 3),
            "embedding": round(embedding_seconds, 3),
            "reranking": round(reranking_seconds, 3),
            "total": round(time.perf_counter() - total_started, 3),
        },
        "counts": {
            "pages": page_count,
            "elements": len(elements),
            "chunks": len(records),
            "vector_hits": len(vector),
            "keyword_hits": len(keyword_first),
            "reranked": len(reranked),
            "selected_contexts": len(selected),
            "texts": len(texts),
            "tables": len(tables),
            "images": len(images),
            "citations": len(citations),
        },
        "quality": element_summary,
        "chunking": {
            key: value
            for key, value in chunk_metrics.items()
            if key != "parent_chunks_data"
        },
        "top": {
            "vector_similarity": vector[0].get("similarity") if vector else None,
            "keyword_score": keyword_first[0].get("_bm25_score")
            if keyword_first
            else None,
            "reranker_score": reranked[0].get("_reranker_score")
            if reranked
            else None,
            "page": reranked[0].get("page_number") if reranked else None,
        },
        "citation": {
            "verified": verification.verified,
            "source_id": source_id,
            "claim": claim,
            "claim_support": verification.claim_support,
        },
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--query",
        default="Theodorsen Garrick aerodynamic theory",
    )
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF does not exist: {args.pdf}")
    report = run(args.pdf, args.query)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
