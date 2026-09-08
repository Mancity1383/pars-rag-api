from __future__ import annotations

import re
import threading

import pytest
from fastapi import HTTPException

from src.config.index import appConfig
from src.rag.ingestion.chunking import compose_embedding_content, count_tokens
from src.rag.retrieval.index import _validate_embedding_index_compatibility
from src.services.llm import TookaLocalEmbeddings

pytestmark = [pytest.mark.unit, pytest.mark.contract, pytest.mark.persian]


class _Vector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class _RecordingModel:
    def __init__(self):
        self.inputs = []

    def encode(self, texts, **_kwargs):
        self.inputs.append(texts)
        if isinstance(texts, list):
            return [_Vector([1.0, 0.0]) for _ in texts]
        return _Vector([1.0, 0.0])


def _embedding_stub() -> TookaLocalEmbeddings:
    embeddings = object.__new__(TookaLocalEmbeddings)
    embeddings.model = _RecordingModel()
    embeddings.device = "cpu"
    embeddings._encode_lock = threading.Lock()
    embeddings._effective_embedding_batch_size = 8
    embeddings.query_prefix = "سوال: "
    embeddings.document_prefix = "متن: "
    return embeddings


def test_asymmetric_embedding_profile_formats_queries_and_documents_differently(
    monkeypatch,
):
    embeddings = _embedding_stub()
    monkeypatch.setitem(appConfig, "embedding_batch_size", 8)

    embeddings.embed_documents(["  سند فارسی  "])
    embeddings.embed_query("  پرسش فارسی  ")

    assert embeddings.model.inputs[0] == ["متن: سند فارسی"]
    assert embeddings.model.inputs[1] == "سوال: پرسش فارسی"


def test_default_embedding_signature_and_partition_threshold_are_configured():
    assert appConfig["embedding_profile"]
    assert appConfig["embedding_index_signature"]
    assert appConfig["pdf_page_min_quality"] == pytest.approx(0.62)
    assert appConfig["pdf_min_partition_page_quality"] == pytest.approx(0.62)
    assert appConfig["pdf_structure_gate_mode"] in {"reject", "warn"}
    assert appConfig["pdf_min_structure_quality"] == pytest.approx(0.75)


def test_plain_profile_accepts_unsigned_legacy_index(monkeypatch):
    monkeypatch.setitem(appConfig, "embedding_profile", "plain")
    monkeypatch.setitem(appConfig, "embedding_index_signature", "tooka")

    _validate_embedding_index_compatibility(
        [
            {
                "id": "doc-1",
                "processing_status": "completed",
                "active_generation_id": "generation-1",
                "processing_details": {},
            }
        ]
    )


def test_profile_change_rejects_unsigned_or_mismatched_active_indexes(monkeypatch):
    monkeypatch.setitem(appConfig, "embedding_profile", "tooka-v2")
    monkeypatch.setitem(
        appConfig,
        "embedding_index_signature",
        "tooka-sbert-fa-large@tooka-v2",
    )

    with pytest.raises(HTTPException) as error:
        _validate_embedding_index_compatibility(
            [
                {
                    "id": "legacy-doc",
                    "processing_status": "completed",
                    "active_generation_id": "generation-1",
                    "processing_details": {},
                }
            ]
        )

    assert error.value.status_code == 409
    assert "Re-index every" in str(error.value.detail)


def test_matching_signed_index_is_accepted_for_asymmetric_profile(monkeypatch):
    signature = "tooka-sbert-fa-large@tooka-v2"
    monkeypatch.setitem(appConfig, "embedding_profile", "tooka-v2")
    monkeypatch.setitem(appConfig, "embedding_index_signature", signature)

    _validate_embedding_index_compatibility(
        [
            {
                "id": "doc-1",
                "processing_status": "completed",
                "active_generation_id": "generation-1",
                "processing_details": {"embedding_index": {"signature": signature}},
            }
        ]
    )


class _WordOffsetTokenizer:
    def __call__(self, text, **_kwargs):
        offsets = [match.span() for match in re.finditer(r"\S+", text)]
        return {
            "input_ids": list(range(len(offsets))),
            "offset_mapping": offsets,
        }

    @staticmethod
    def num_special_tokens_to_add(pair=False):
        return 2


def test_embedding_composition_is_bounded_and_preserves_source_budget():
    tokenizer = _WordOffsetTokenizer()
    base = " ".join(f"source-{index}" for index in range(100))
    enrichment = " ".join(f"summary-{index}" for index in range(100))

    result = compose_embedding_content(
        base_text=base,
        enrichment_text=enrichment,
        tokenizer=tokenizer,
        max_sequence_tokens=50,
        prefix_reserve_tokens=3,
        max_enrichment_fraction=0.25,
    )

    # 50 - 2 tokenizer special tokens - 3 profile-prefix reserve.
    assert count_tokens(tokenizer, result) <= 45
    assert "source-0" in result
    assert "summary-0" in result
    assert result.count("source-") > result.count("summary-")
