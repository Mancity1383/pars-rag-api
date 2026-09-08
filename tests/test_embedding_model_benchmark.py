from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.scripts.benchmark_embedding_models import (
    build_model_specs,
    exact_cosine_top_k,
    load_mteb_dataset,
    paired_significance,
    retrieval_metrics,
    validate_local_model,
)

pytestmark = [pytest.mark.unit, pytest.mark.eval, pytest.mark.persian]


def _write_parquet_dataset(root: Path) -> None:
    for folder in ("corpus", "queries", "qrels"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"_id": "d1", "title": "الف", "text": "سند اول"},
            {"_id": "d2", "title": "ب", "text": "سند دوم"},
            {"_id": "d3", "title": "پ", "text": "سند نامرتبط"},
            {"_id": "d4", "title": "ت", "text": "حواس پرت کن"},
        ]
    ).to_parquet(root / "corpus" / "test.parquet", index=False)
    pd.DataFrame(
        [
            {"_id": "q1", "text": "اول"},
            {"_id": "q2", "text": "دوم"},
            {"_id": "q-empty", "text": "بدون پاسخ مثبت"},
        ]
    ).to_parquet(root / "queries" / "test.parquet", index=False)
    pd.DataFrame(
        [
            {"query-id": "q1", "corpus-id": "d1", "score": 1},
            {"query-id": "q1", "corpus-id": "d3", "score": 0},
            {"query-id": "q2", "corpus-id": "d2", "score": 1},
            {"query-id": "q-empty", "corpus-id": "d4", "score": 0},
        ]
    ).to_parquet(root / "qrels" / "test.parquet", index=False)


def test_model_profiles_keep_asymmetric_tooka_prefixes_explicit():
    specs = build_model_specs(
        ["legacy=tooka_local_model", "corrected=tooka_local_model"],
        ["legacy=plain", "corrected=tooka-v2"],
    )

    assert specs[0].query_prefix == ""
    assert specs[0].document_prefix == ""
    assert specs[1].query_prefix == "سوال: "
    assert specs[1].document_prefix == "متن: "


def test_dataset_loader_excludes_zero_qrels_and_preserves_positives_in_smoke_sample(
    tmp_path: Path,
):
    _write_parquet_dataset(tmp_path)

    dataset = load_mteb_dataset(tmp_path, smoke_max_documents=3, seed=7)

    assert dataset.query_ids == ["q1", "q2"]
    assert dataset.excluded_queries_without_positive_qrels == 1
    assert set(dataset.qrels["q1"]) == {"d1"}
    assert set(dataset.qrels["q2"]) == {"d2"}
    assert {"d1", "d2"}.issubset(dataset.corpus_ids)
    assert len(dataset.corpus_ids) == 3
    assert dataset.sampled is True


def test_exact_cosine_ranking_and_standard_metrics_are_correct():
    corpus = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.7, 0.7],
        ],
        dtype=np.float32,
    )
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    queries = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    indices, scores = exact_cosine_top_k(
        queries,
        corpus,
        k=3,
        query_batch_size=1,
        corpus_block_size=2,
    )
    ranked = [[f"d{index + 1}" for index in row] for row in indices]
    aggregate, per_query = retrieval_metrics(
        query_ids=["q1", "q2"],
        ranked_corpus_ids=ranked,
        qrels={"q1": {"d1": 1.0}, "q2": {"d2": 1.0}},
    )

    assert ranked[0][0] == "d1"
    assert ranked[1][0] == "d2"
    assert scores[0][0] == pytest.approx(1.0)
    assert aggregate["nDCG@10"] == pytest.approx(1.0)
    assert aggregate["MAP@100"] == pytest.approx(1.0)
    assert aggregate["MRR@10"] == pytest.approx(1.0)
    assert per_query["Recall@1"] == [1.0, 1.0]


def test_paired_significance_reports_direction_and_reproducible_interval():
    baseline = [0.0] * 40
    candidate = [0.2] * 40

    first = paired_significance(
        candidate,
        baseline,
        seed=10,
        bootstrap_samples=300,
        permutation_samples=500,
    )
    second = paired_significance(
        candidate,
        baseline,
        seed=10,
        bootstrap_samples=300,
        permutation_samples=500,
    )

    assert first == second
    assert first["mean_difference"] == pytest.approx(0.2)
    assert first["bootstrap_ci_95_low"] > 0
    assert first["paired_randomization_p_two_sided"] < 0.05


def test_partial_gated_model_download_is_rejected(tmp_path: Path):
    (tmp_path / "README.md").write_text(
        json.dumps({"extra_gated": True}), encoding="utf-8"
    )

    complete, reason = validate_local_model(str(tmp_path))

    assert complete is False
    assert "incomplete local model" in str(reason)
    assert "missing model weights" in str(reason)
