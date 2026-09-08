from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import pytest

from evaluation.coverage import analyze_coverage, validate_coverage
from evaluation.dataset import load_dataset, validate_records
from evaluation.metrics import (
    aggregate_metrics,
    evaluate_record,
    identifier_grounding,
    numeric_grounding,
    source_ranking_metrics,
)
from evaluation.scripts import generate_benchmark_dataset, run_evaluation
from evaluation.scripts.generate_benchmark_dataset import _split_for

pytestmark = [pytest.mark.eval]


def test_high_quality_pair_scores_above_hallucinated_pair():
    common = {
        "id": "quality",
        "question": "What is the pressure?",
        "reference_answer": "The pressure is 12 bar.",
        "retrieved_contexts": ["Inspection result: pressure is 12 bar."],
        "expected_sources": ["inspection"],
        "retrieved_sources": ["inspection"],
        "question_type": "factoid",
        "language": "en",
        "answerable": True,
    }
    grounded = evaluate_record(
        {**common, "generated_answer": "The pressure is 12 bar."}
    )
    hallucinated = evaluate_record(
        {**common, "generated_answer": "The pressure is 91 bar."}
    )

    assert (
        grounded["lexical_answer_similarity"]
        > hallucinated["lexical_answer_similarity"]
    )
    assert grounded["numeric_grounding"] == 1.0
    assert hallucinated["numeric_grounding"] == 0.0
    assert "faithfulness" not in grounded
    assert grounded["lexical_grounding"] > hallucinated["lexical_grounding"]


def test_citation_metrics_require_correct_file_page_and_chunk():
    common = {
        "generated_answer": "The pressure is 12 bar.",
        "reference_answer": "The pressure is 12 bar.",
        "retrieved_contexts": ["The pressure is 12 bar."],
        "answerable": True,
        "expected_citations": [
            {
                "document_id": "doc-1",
                "filename": "report.pdf",
                "page": 7,
                "chunk_id": "chunk-7",
            }
        ],
    }
    correct = evaluate_record(
        {
            **common,
            "retrieved_citations": [
                {
                    "document_id": "doc-1",
                    "filename": "report.pdf",
                    "page": 7,
                    "chunk_id": "chunk-7",
                }
            ],
        }
    )
    wrong_page = evaluate_record(
        {
            **common,
            "retrieved_citations": [
                {
                    "document_id": "doc-1",
                    "filename": "report.pdf",
                    "page": 8,
                    "chunk_id": "chunk-7",
                }
            ],
        }
    )

    assert correct["citation_precision"] == 1.0
    assert correct["citation_recall"] == 1.0
    assert wrong_page["citation_precision"] == 0.0
    assert wrong_page["citation_recall"] == 0.0


def test_answer_citation_precision_is_separate_from_retrieval_candidates():
    expected = {
        "document_id": "doc-1",
        "filename": "report.pdf",
        "page": 7,
        "chunk_id": "chunk-7",
    }
    distractor = {
        "document_id": "doc-2",
        "filename": "other.pdf",
        "page": 3,
        "chunk_id": "chunk-3",
    }
    result = evaluate_record(
        {
            "generated_answer": "The pressure is 12 bar.",
            "reference_answer": "The pressure is 12 bar.",
            "retrieved_contexts": ["The pressure is 12 bar."],
            "answerable": True,
            "expected_citations": [expected],
            "retrieved_citations": [expected, distractor],
            "answer_citations": [expected],
            "answer_citations_labeled": True,
        }
    )

    assert result["retrieval_citation_precision"] == 0.5
    assert result["retrieval_citation_recall"] == 1.0
    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 1.0


def test_page_citation_with_multiple_chunks_is_scored_once():
    result = evaluate_record(
        {
            "generated_answer": "The pressure is 12 bar.",
            "reference_answer": "The pressure is 12 bar.",
            "retrieved_contexts": ["The pressure is 12 bar."],
            "answerable": True,
            "expected_citations": [
                {
                    "document_id": "doc-1",
                    "filename": "report.pdf",
                    "page": 7,
                    "chunk_id": "chunk-2",
                }
            ],
            "retrieved_citations": [
                {
                    "document_id": "doc-1",
                    "filename": "report.pdf",
                    "page": 7,
                    "chunk_id": "chunk-1",
                    "chunk_ids": ["chunk-1", "chunk-2", "chunk-3"],
                }
            ],
        }
    )

    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 1.0


def test_collector_preserves_all_chunk_ids_aggregated_on_one_page():
    from evaluation.scripts.collect_data import _citation_chunk_ids

    citations = [
        {
            "chunk_id": "chunk-1",
            "chunk_ids": ["chunk-1", "chunk-2"],
        },
        {"chunk_id": "chunk-2"},
        {"chunk_id": "chunk-3"},
    ]

    assert _citation_chunk_ids(citations) == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
    ]


def test_collection_resume_skips_completed_questions(monkeypatch):
    from evaluation.scripts import collect_data

    questions = [
        {
            "id": "q-1",
            "question": "First question?",
            "reference_answer": "first",
            "answerable": True,
        },
        {
            "id": "q-2",
            "question": "Second question?",
            "reference_answer": "second",
            "answerable": True,
        },
    ]
    calls = []

    def retrieve(_project_id, question):
        calls.append(question)
        return [f"context for {question}"], [], [], []

    monkeypatch.setattr(collect_data, "retrieve_context", retrieve)
    monkeypatch.setattr(
        collect_data,
        "prepare_prompt_and_invoke_llm_with_citations",
        lambda question, *_args, **_kwargs: (
            question.replace("question?", ""),
            [],
        ),
    )

    first_run = collect_data.collect_rag_data("project", questions)
    calls.clear()
    resumed = collect_data.collect_rag_data(
        "project",
        questions,
        initial_records=[first_run[0]],
    )

    assert calls == ["Second question?"]
    assert [record["id"] for record in resumed] == ["q-1", "q-2"]


def test_collector_passes_images_to_the_production_prompt_path(monkeypatch):
    from evaluation.scripts import collect_data

    captured = {}
    monkeypatch.setattr(
        collect_data,
        "retrieve_context",
        lambda _project_id, _question: (
            ["text"],
            ["image-payload"],
            ["table"],
            [],
        ),
    )

    def invoke(question, texts, images, tables, citations, **_kwargs):
        captured.update(
            question=question,
            texts=texts,
            images=images,
            tables=tables,
            citations=citations,
        )
        return "answer", []

    monkeypatch.setattr(
        collect_data,
        "prepare_prompt_and_invoke_llm_with_citations",
        invoke,
    )
    collect_data.collect_rag_data(
        "project",
        [{"id": "q", "question": "Question?", "reference_answer": "answer"}],
    )

    assert captured["images"] == ["image-payload"]


def test_collector_uses_production_abstention_when_retrieval_is_empty(monkeypatch):
    from evaluation.scripts import collect_data

    monkeypatch.setattr(
        collect_data,
        "retrieve_context",
        lambda _project_id, _question: ([], [], [], []),
    )
    monkeypatch.setattr(
        collect_data,
        "prepare_prompt_and_invoke_llm_with_citations",
        lambda *_args: pytest.fail("prompt must not run without retrieved evidence"),
    )
    records = collect_data.collect_rag_data(
        "project",
        [{"id": "q", "question": "Unknown?", "answerable": False}],
    )

    assert records[0]["generated_answer"].startswith("اطلاعاتی در این زمینه")


def test_minimum_coverage_profile_accepts_balanced_fifty_record_dataset():
    document_types = ("pdf", "docx", "xlsx")
    capabilities = (
        "multi_step",
        "comparison",
        "multi_source",
        "citation",
        "hard_retrieval",
        "noise",
        "table",
    )
    records = [
        {
            "language": "fa" if index % 2 == 0 else "en",
            "answerable": index >= 5,
            "question_type": capabilities[index % len(capabilities)],
            "expected_sources": ["a", "b"] if index % 10 == 0 else ["a"],
            "expected_citations": [{"document_id": "a"}],
            "metadata": {
                "document_type": document_types[index % len(document_types)],
                "difficulty": ("easy", "medium", "hard")[index % 3],
                "capabilities": list(capabilities),
            },
        }
        for index in range(50)
    ]

    report = validate_coverage(records, "minimum")

    assert report["total_records"] == 50
    assert analyze_coverage(records)["languages"]["fa"]["ratio"] == 0.5


def test_table_content_is_counted_independently_from_xlsx_container():
    report = analyze_coverage(
        [
            {
                "question_type": "table_reasoning",
                "metadata": {
                    "document_type": "xlsx",
                    "content_types": ["table"],
                },
            }
        ]
    )

    assert report["document_types"]["xlsx"]["count"] == 1
    assert report["capabilities"]["table"]["count"] == 1


def test_development_coverage_rejects_smoke_sized_dataset():
    with pytest.raises(ValueError, match="records=1 < 100"):
        validate_coverage(
            [
                {
                    "language": "fa",
                    "answerable": True,
                    "metadata": {"document_type": "pdf"},
                }
            ],
            "development",
        )


def test_unanswerable_detection_is_bilingual_and_not_applied_to_answerable():
    persian = evaluate_record(
        {
            "generated_answer": "این مقدار در اسناد ارائه‌شده ذکر نشده است.",
            "retrieved_contexts": [],
            "answerable": False,
        }
    )
    english = evaluate_record(
        {
            "generated_answer": "The supplied documents do not contain it.",
            "retrieved_contexts": [],
            "answerable": False,
        }
    )
    answerable = evaluate_record(
        {
            "generated_answer": "The context does not contain noise.",
            "retrieved_contexts": ["The context does not contain noise."],
            "reference_answer": "The context does not contain noise.",
            "answerable": True,
        }
    )

    assert persian["unanswerable_detection"] == 1.0
    assert english["unanswerable_detection"] == 1.0
    assert answerable["unanswerable_detection"] is None


def test_empty_answer_and_empty_context_are_scored_explicitly():
    empty_answer = evaluate_record(
        {
            "generated_answer": "",
            "reference_answer": "The pressure is 12 bar.",
            "retrieved_contexts": ["The pressure is 12 bar."],
            "answerable": True,
        }
    )
    empty_context = evaluate_record(
        {
            "generated_answer": "The pressure is 12 bar.",
            "reference_answer": "The pressure is 12 bar.",
            "retrieved_contexts": [],
            "answerable": True,
        }
    )

    assert empty_answer["lexical_answer_similarity"] == 0.0
    assert empty_answer["lexical_grounding"] == 0.0
    assert empty_context["context_precision"] == 0.0
    assert empty_context["context_recall"] == 0.0
    assert empty_context["lexical_grounding"] == 0.0


def test_numeric_grounding_normalizes_persian_digits_directly():
    assert numeric_grounding("مقدار ۱۲٫۵ است", ["مقدار ثبت‌شده ۱۲٫۵ است"]) == 1.0
    assert numeric_grounding("مقدار ۱۳ است", ["مقدار ثبت‌شده ۱۲ است"]) == 0.0


def test_numeric_derivation_warns_when_context_exceeds_safe_cap():
    context = " ".join(str(value) for value in range(25))
    with pytest.warns(RuntimeWarning, match="limited to the first 24"):
        assert (
            numeric_grounding("مقدار 1 است", [context], allow_derivations=True) == 1.0
        )


def test_identifier_grounding_rejects_partial_identifier_matches():
    answer = "شناسه‌ها ITEM-X9A2048 و AB-200 هستند."
    contexts = ["فقط شناسه ITEM-X9A2048 ثبت شده است؛ AB-20 شناسه دیگری است."]

    assert identifier_grounding(answer, contexts) == 0.5


def test_source_metrics_reward_relevant_rank_and_deduplicate_sources():
    best = source_ranking_metrics(["a", "b"], ["a", "a", "b", "noise"], k=3)
    late = source_ranking_metrics(["a", "b"], ["noise", "a", "b"], k=3)

    assert best["source_recall"] == 1.0
    assert best["mrr"] == 1.0
    assert best["ndcg_at_k"] > late["ndcg_at_k"]
    assert late["mrr"] == 0.5


def test_dataset_rejects_duplicate_questions_after_persian_normalization():
    records = [
        {"question": "كدام قطعه؟", "reference_answer": "الف"},
        {"question": "کدام قطعه؟", "reference_answer": "ب"},
    ]
    with pytest.raises(ValueError, match="duplicate benchmark question"):
        validate_records(records)


def test_dataset_allows_only_explicit_clean_noisy_duplicate_pair():
    records = validate_records(
        [
            {
                "id": "clean",
                "question": "Which port?",
                "reference_answer": "8443",
                "noise_group": "port",
                "noise_variant": "clean",
            },
            {
                "id": "noisy",
                "question": "Which port?",
                "reference_answer": "8443",
                "noise_group": "port",
                "noise_variant": "noisy",
            },
        ]
    )
    assert {record["noise_variant"] for record in records} == {
        "clean",
        "noisy",
    }


def test_noise_robustness_measures_answer_stability_not_context_precision():
    records = [
        {
            "id": "clean",
            "question": "Which port?",
            "reference_answer": "Port 8443.",
            "generated_answer": "Port 8443.",
            "retrieved_contexts": ["Port 8443."],
            "expected_sources": ["relevant"],
            "retrieved_sources": ["relevant"],
            "answerable": True,
            "noise_group": "port",
            "noise_variant": "clean",
        },
        {
            "id": "noisy",
            "question": "Which port?",
            "reference_answer": "Port 8443.",
            "generated_answer": "Port 8443.",
            "retrieved_contexts": ["Port 8443.", "noise one", "noise two"],
            "expected_sources": ["relevant"],
            "retrieved_sources": ["relevant", "noise-1", "noise-2"],
            "answerable": True,
            "noise_group": "port",
            "noise_variant": "noisy",
        },
    ]
    results = [evaluate_record(record) for record in records]
    run_evaluation.add_noise_robustness(records, results)

    assert results[1]["context_precision"] == pytest.approx(1 / 3)
    assert results[1]["noise_answer_consistency"] == 1.0
    assert results[1]["noise_robustness"] == 1.0


def test_semantic_support_is_reference_calibrated_not_raw_cosine():
    assert run_evaluation._calibrated_support(0.62, 0.60) == 1.0
    assert run_evaluation._calibrated_support(0.30, 0.60) == 0.5
    assert run_evaluation._calibrated_support(0.30, 0.0) is None
    assert run_evaluation._calibrated_support(0.0, 0.60) == 0.0


def test_semantic_support_uses_labelled_chunks_and_excludes_noise():
    record = {
        "retrieved_contexts": ["relevant evidence", "unrelated noise"],
        "retrieved_chunk_ids": ["chunk-good", "chunk-noise"],
        "expected_chunk_ids": ["chunk-good"],
        "chunk_relevance_labeled": True,
    }
    assert run_evaluation._support_context(record) == "relevant evidence"


def test_support_context_falls_back_safely_for_misaligned_labels():
    record = {
        "retrieved_contexts": ["first", "second"],
        "retrieved_chunk_ids": ["only-one-id"],
        "expected_chunk_ids": ["only-one-id"],
        "chunk_relevance_labeled": True,
    }
    assert run_evaluation._support_context(record) == "first\n\nsecond"


def test_local_embedding_metric_uses_configured_embedder(monkeypatch):
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setitem(
        sys.modules,
        "src.services.llm",
        SimpleNamespace(openAI={"embeddings": FakeEmbeddings()}),
    )
    records = [
        {
            "generated_answer": "answer",
            "reference_answer": "reference",
            "retrieved_contexts": ["evidence"],
        }
    ]
    results = [{"numeric_grounding": 1.0, "identifier_grounding": 1.0}]

    run_evaluation.add_local_embedding_metric(records, results)

    assert results[0]["answer_semantic_similarity"] == 1.0
    assert results[0]["semantic_grounding"] == 1.0
    assert results[0]["faithfulness"] == 1.0


def test_llm_judge_parses_bounded_json_scores(monkeypatch):
    class FakeJudge:
        def invoke(self, messages):
            assert len(messages) == 2
            return SimpleNamespace(
                content='```json\n{"faithfulness": 0.8, "answer_relevancy": 0.9}\n```'
            )

    monkeypatch.setitem(
        sys.modules,
        "src.services.llm",
        SimpleNamespace(openAI={"chat_llm": FakeJudge()}),
    )
    records = [
        {
            "question": "question",
            "reference_answer": "reference",
            "generated_answer": "answer",
            "retrieved_contexts": ["context"],
            "answerable": True,
        }
    ]
    results = [{}]

    run_evaluation.add_project_llm_judge(records, results)

    assert results[0]["llm_judge_faithfulness"] == 0.8
    assert results[0]["llm_judge_answer_relevancy"] == 0.9


def test_chunk_labels_take_precedence_over_source_level_precision():
    result = evaluate_record(
        {
            "generated_answer": "answer",
            "reference_answer": "answer",
            "retrieved_contexts": ["answer", "noise"],
            "expected_sources": ["document"],
            "retrieved_sources": ["document"],
            "expected_chunk_ids": ["document:relevant"],
            "retrieved_chunk_ids": ["document:relevant", "document:noise"],
            "chunk_relevance_labeled": True,
            "answerable": True,
        }
    )

    assert result["source_precision"] == 1.0
    assert result["chunk_precision"] == 0.5
    assert result["context_precision"] == 0.5


def test_legacy_dataset_schema_is_migrated(write_eval_dataset):
    path = write_eval_dataset(
        [
            {
                "question": "What is X?",
                "answer": "X is one.",
                "contexts": ["X is one."],
            }
        ]
    )
    record = load_dataset(path)[0]

    assert record["generated_answer"] == "X is one."
    assert record["retrieved_contexts"] == ["X is one."]
    assert record["reference_answer"] == ""


def test_offline_runner_writes_all_artifacts_without_loading_llm(
    eval_benchmark_dataset,
    write_eval_dataset,
    tmp_path,
    monkeypatch,
):
    dataset = write_eval_dataset(eval_benchmark_dataset)
    output = tmp_path / "results"

    def forbidden(*args, **kwargs):
        raise AssertionError("offline evaluation must not load embeddings or LLM")

    monkeypatch.setattr(run_evaluation, "add_local_embedding_metric", forbidden)
    monkeypatch.setattr(run_evaluation, "add_project_llm_judge", forbidden)
    args = argparse.Namespace(
        dataset=dataset,
        output_dir=output,
        split=None,
        rank_k=10,
        require_reference=False,
        local_embeddings=False,
        live_judge=False,
        fail_under=[],
    )
    results, aggregate = run_evaluation.run(args)

    assert len(results) == 11
    assert aggregate["context_recall"] == pytest.approx(1.0)
    assert (output / "results.csv").exists()
    assert (output / "report.md").exists()
    assert (output / "summary.svg").exists()
    assert (output / "coverage.json").exists()
    assert (output / "manifest.json").exists()


def test_runner_threshold_failure_is_machine_actionable(
    eval_benchmark_dataset,
    write_eval_dataset,
    tmp_path,
):
    dataset = write_eval_dataset(eval_benchmark_dataset)
    args = argparse.Namespace(
        dataset=dataset,
        output_dir=tmp_path / "results",
        split=None,
        rank_k=10,
        require_reference=False,
        local_embeddings=False,
        live_judge=False,
        fail_under=["faithfulness=1"],
    )
    with pytest.raises(RuntimeError, match="evaluation threshold failure"):
        run_evaluation.run(args)


def test_release_profile_has_mandatory_minimum_and_maximum_thresholds():
    minimums, maximums = run_evaluation.effective_thresholds(
        "release",
        [],
        [],
    )

    assert minimums["faithfulness"] == 0.85
    assert minimums["unanswerable_detection"] == 0.90
    assert maximums["latency_p95_ms"] == 15000.0


def test_aggregate_ignores_missing_optional_metrics():
    aggregate = aggregate_metrics(
        [
            {"faithfulness": 1.0, "mrr": None},
            {"faithfulness": 0.0, "mrr": 0.5},
        ]
    )
    assert aggregate == {"faithfulness": 0.5, "mrr": 0.5}


def test_benchmark_split_is_stable_and_seed_sensitive():
    first = _split_for("record-1", "seed-a", 0.5)
    assert first == _split_for("record-1", "seed-a", 0.5)
    observed = {_split_for(f"record-{index}", "seed-a", 0.5) for index in range(20)}
    assert observed == {"dev", "test"}


def test_benchmark_generator_keeps_noise_pair_in_same_split(
    write_eval_dataset,
    tmp_path,
):
    source = write_eval_dataset(
        [
            {
                "id": "clean",
                "question": "Which port?",
                "reference_answer": "8443",
                "noise_group": "port-pair",
                "noise_variant": "clean",
            },
            {
                "id": "noisy",
                "question": "Which port?",
                "reference_answer": "8443",
                "noise_group": "port-pair",
                "noise_variant": "noisy",
            },
        ],
        name="noise-pair.json",
    )
    output = tmp_path / "split.json"

    assert (
        generate_benchmark_dataset.main(
            [
                "--input",
                str(source),
                "--output",
                str(output),
                "--test-ratio",
                "0.5",
            ]
        )
        == 0
    )
    records = load_dataset(output)
    assert len({record["split"] for record in records}) == 1


def test_chunking_grid_search_evaluates_configs():
    from evaluation.scripts.chunking_grid_search import (
        evaluate_chunking_config,
        run_grid_search,
    )

    eval_records = [
        {
            "query": "Where is port 80?",
            "expected_chunk_ids": ["doc-1:c1"],
            "retrieved_chunk_ids_by_config": {
                '{"max_tokens":256,"overlap_tokens":0}': [
                    "doc-1:c2",
                    "doc-1:c1",
                ],
                '{"max_tokens":256,"overlap_tokens":32}': [
                    "doc-1:c1",
                    "doc-1:c2",
                ],
            },
        },
        {
            "query": "Where is port 443?",
            "expected_chunk_ids": ["doc-2:c1"],
            "retrieved_chunk_ids_by_config": {
                '{"max_tokens":256,"overlap_tokens":0}': [
                    "doc-3:c1",
                    "doc-2:c1",
                ],
                '{"max_tokens":256,"overlap_tokens":32}': [
                    "doc-3:c1",
                    "doc-2:c1",
                ],
            },
        },
    ]

    metrics = evaluate_chunking_config(eval_records, {"max_tokens": 256, "overlap_tokens": 32})
    assert metrics["sample_count"] == 2
    assert metrics["recall_at_5"] == 1.0
    assert metrics["recall_at_10"] == 1.0
    assert metrics["mrr"] == 0.75

    grid_results = run_grid_search(
        eval_records,
        grid={"max_tokens": [256], "overlap_tokens": [0, 32]},
    )
    assert len(grid_results) == 2
    assert all("recall_at_5" in result for result in grid_results)


def test_chunking_grid_search_rejects_static_retrieval_results():
    from evaluation.scripts.chunking_grid_search import evaluate_chunking_config

    with pytest.raises(ValueError, match="single static retrieved_chunk_ids"):
        evaluate_chunking_config(
            [
                {
                    "expected_chunk_ids": ["c1"],
                    "retrieved_chunk_ids": ["c1"],
                }
            ],
            {"max_tokens": 256, "overlap_tokens": 0},
        )


def test_chunking_grid_search_rejects_encoder_truncation():
    from evaluation.scripts.chunking_grid_search import validate_grid

    with pytest.raises(ValueError, match="exceeds the usable embedding window"):
        validate_grid(
            {"max_tokens": [384, 768], "overlap_tokens": [64]},
            embedding_max_sequence_tokens=512,
            reserved_tokens=16,
        )
