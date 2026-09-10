"""Offline claim/span regressions and parser-to-verifier integration contracts."""

import json

import pytest

from src.rag.retrieval.citation_nli import CitationNLIScorer, NLIScore
from src.rag.retrieval.citation_verifier import (
    _claims,
    infer_verified_answer_citations,
    verify_answer_citations,
)
from src.rag.retrieval.grounded_prompt import parse_grounded_response


class Scorer:
    def __init__(self, score=NLIScore(0.95, 0.04, 0.01)):
        self.score = score
        self.pairs = []

    def score_pairs(self, pairs):
        self.pairs.extend(pairs)
        return [self.score] * len(pairs)


@pytest.fixture(
    params=[
        pytest.param("verifier", marks=pytest.mark.unit),
        pytest.param("parser", marks=pytest.mark.integration),
    ]
)
def check(request):
    """Run each safety example both directly and through the JSON boundary."""

    def run(claim, evidence, *, quote=None, spans=None, citations=None, **options):
        sources = citations or [{"source_id": "S1", "content": evidence}]
        mapping = [
            {
                "claim": claim,
                "evidence_spans": spans
                or [{"source_id": "S1", "quote": evidence if quote is None else quote}],
            }
        ]
        if request.param == "verifier":
            return verify_answer_citations(
                claim,
                sources,
                claim_attributions=mapping,
                require_claim_spans=True,
                **options,
            ).verified
        _, selected = parse_grounded_response(
            json.dumps(
                {"answer": claim, "claim_citations": mapping}, ensure_ascii=False
            ),
            sources,
            require_claim_spans=True,
            **options,
        )
        return bool(selected)

    return run


@pytest.mark.contract
def test_only_selected_quote_can_support_claim(check):
    assert not check(
        "The motor is active.",
        "The motor is active. Unrelated detail.",
        quote="Unrelated detail.",
    )


@pytest.mark.contract
def test_quote_cannot_crop_away_negation(check):
    assert not check(
        "The motor is active.",
        "It is not true that The motor is active.",
        quote="The motor is active.",
    )


@pytest.mark.contract
def test_model_sees_quote_and_offsets_preserve_original_text(check):
    claim = "The motor is active."
    scorer = Scorer()
    assert check(
        claim, "  Other detail. " + claim + "  ", quote=claim, semantic_scorer=scorer
    )
    assert scorer.pairs == [(claim, claim)]


@pytest.mark.unit
def test_repeated_excerpt_text_can_be_resolved_by_chunk():
    claim = "The motor is active."
    citation = {
        "source_id": "S1",
        "excerpts": [
            {"chunk_id": "c1", "page": 1, "content": claim},
            {"chunk_id": "c2", "page": 2, "content": "  " + claim + "  "},
        ],
    }
    result = verify_answer_citations(
        claim,
        [citation],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [
                    {"source_id": "S1", "quote": claim, "chunk_id": "c2", "page": 2}
                ],
            }
        ],
    )
    assert result.verified
    span = result.claim_support[0]
    assert (span["start"], span["end"], span["page"]) == (2, 2 + len(claim), 2)
    assert (
        citation["excerpts"][span["excerpt_index"]]["content"][
            span["start"] : span["end"]
        ]
        == claim
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "answer",
    [
        "Dr. Smith approved it.",
        "-12 is the recorded temperature.",
        "1.5 is the measured ratio.",
        "موتور فعال است؛ شیر بسته است.",
    ],
)
def test_segmented_claims_keep_valid_attributions(check, answer):
    assert check(answer, answer)


@pytest.mark.contract
@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Alice hired Bob.", "Bob hired Alice."),
        ("علی رضا را استخدام کرد.", "رضا علی را استخدام کرد."),
        ("Alice hired Bob.", "Alice hired Carol."),
    ],
)
def test_lexical_similarity_is_not_entailment(check, claim, evidence):
    assert not check(claim, evidence)
    assert not check(claim, evidence, semantic_scorer=Scorer(), semantic_required=True)
    assert not check(claim, evidence, semantic_scorer=Scorer(NLIScore(0.05, 0.9, 0.05)))


@pytest.mark.contract
def test_passive_person_relation_is_not_a_role_reversal(check):
    assert check(
        "Bob was hired by Alice.",
        "Alice hired Bob.",
        semantic_scorer=Scorer(),
        semantic_required=True,
    )
    assert check(
        "رضا توسط علی استخدام شد.",
        "علی رضا را استخدام کرد.",
        semantic_scorer=Scorer(),
        semantic_required=True,
    )


@pytest.mark.contract
def test_real_model_role_reversal_score_is_vetoed(check):
    assert not check(
        "Bob hired Alice.",
        "Alice hired Bob.",
        semantic_scorer=Scorer(NLIScore(0.8405, 0.0336, 0.1258)),
        semantic_required=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("-12 is the recorded temperature.", ["-12 is the recorded temperature."]),
        ("1.5 is the measured ratio.", ["1.5 is the measured ratio."]),
        ("۱.۵ نسبت ثبت‌شده است.", ["۱.۵ نسبت ثبت‌شده است."]),
        ("1. The motor is active.", ["The motor is active."]),
        (
            "Dr. Smith approved it. The valve is closed.",
            ["Dr. Smith approved it.", "The valve is closed."],
        ),
        ("موتور فعال است؛ شیر بسته است.", ["موتور فعال است؛", "شیر بسته است."]),
    ],
)
def test_claim_boundaries_preserve_numbers_and_names(answer, expected):
    assert _claims(answer) == expected


@pytest.mark.contract
def test_negative_and_decimal_claims_cannot_lose_digits(check):
    assert not check(
        "-12 is the recorded temperature.", "12 is the recorded temperature."
    )
    assert not check("1.5 is the measured ratio.", "5 is the measured ratio.")


@pytest.mark.contract
def test_numeric_paraphrase_with_nli(check):
    assert check(
        "Revenue grew by 20 percent.",
        "Revenue increased by 20 percent.",
        semantic_scorer=Scorer(),
        semantic_required=True,
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("فشار سیستم ۱۲ بار است.", "The system pressure is 12 bar."),
        ("The system pressure is 12 bar.", "فشار سیستم ۱۲ بار است."),
        ("فشار system برابر ۱۲ bar است.", "The system pressure is 12 bar."),
        (
            "Organization earnings rose substantially.",
            "The company reported a significant increase in revenue.",
        ),
    ],
)
def test_multilingual_and_strong_paraphrase_contract(check, claim, evidence):
    assert check(claim, evidence, semantic_scorer=Scorer(), semantic_required=True)


@pytest.mark.contract
@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("فشار سیستم ۹۹ بار است.", "The system pressure is 12 bar."),
        ("Utilization was 50%.", "Utilization was 15 percent."),
        ("Inspection was on 2026-01-02.", "Inspection was on 2026-02-01."),
        (
            "The maximum temperature is 40.",
            "The maximum temperature is 12 and the minimum temperature is 40.",
        ),
        ("موتور فعال نیست.", "The motor is active."),
    ],
)
def test_hard_conflicts_veto_high_nli(check, claim, evidence):
    assert not check(claim, evidence, semantic_scorer=Scorer(), semantic_required=True)


@pytest.mark.contract
@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk_id", "wrong"),
        ("page", 99),
        ("excerpt_index", 3),
        ("start", 9),
        ("end", 9),
    ],
)
def test_explicit_span_locator_must_match(check, field, value):
    claim = "The motor is active."
    assert not check(
        claim,
        claim,
        citations=[
            {
                "source_id": "S1",
                "page": 2,
                "excerpts": [{"chunk_id": "c1", "page": 2, "content": claim}],
            }
        ],
        spans=[{"source_id": "S1", "quote": claim, field: value}],
    )


@pytest.mark.contract
def test_unknown_source_and_wrong_page_are_rejected(check):
    claim = "The motor is active."
    sources = [
        {"source_id": "S1", "page": 1, "content": claim},
        {"source_id": "S2", "page": 2, "content": "The valve is closed."},
    ]
    for source_id in ("S99", "S2"):
        assert not check(
            claim,
            claim,
            citations=sources,
            spans=[{"source_id": source_id, "quote": claim}],
        )


@pytest.mark.contract
def test_unrelated_page_cannot_piggyback_on_supporting_span(check):
    claim = "The motor is active."
    unrelated = "The valve is closed."
    assert not check(
        claim,
        claim,
        citations=[
            {"source_id": "S1", "page": 1, "content": claim},
            {"source_id": "S2", "page": 2, "content": unrelated},
        ],
        spans=[
            {"source_id": "S1", "quote": claim},
            {"source_id": "S2", "quote": unrelated},
        ],
    )


@pytest.mark.contract
def test_joint_support_retains_both_contributing_pages(check):
    pressure = "The pressure is 12 bar."
    temperature = "The temperature is 40 C."
    assert check(
        "The pressure is 12 bar and the temperature is 40 C.",
        pressure,
        citations=[
            {"source_id": "S1", "page": 1, "content": pressure},
            {"source_id": "S2", "page": 2, "content": temperature},
        ],
        spans=[
            {"source_id": "S1", "quote": pressure},
            {"source_id": "S2", "quote": temperature},
        ],
        semantic_scorer=Scorer(),
        semantic_required=True,
    )


@pytest.mark.contract
def test_neutral_vetoes_ordered_lexical_overlap(check):
    assert not check(
        "Alice hired Bob.",
        "Alice reportedly hired Bob.",
        semantic_scorer=Scorer(NLIScore(0.05, 0.9, 0.05)),
    )


@pytest.mark.contract
@pytest.mark.parametrize("scores", [[], [NLIScore(0.9, 0.05, 0.05)] * 2])
def test_inference_malformed_score_count_fails_closed(scores):
    class WrongCount:
        def score_pairs(self, _pairs):
            return scores

    result = infer_verified_answer_citations(
        "The motor is active.",
        [{"source_id": "S1", "content": "The motor is active."}],
        semantic_scorer=WrongCount(),
        semantic_required=True,
    )
    assert not result.verified


@pytest.mark.contract
@pytest.mark.parametrize("error", [TimeoutError, RuntimeError])
def test_scorer_failure_preserves_exact_fallback(check, error):
    class Broken:
        def score_pairs(self, _pairs):
            raise error("unavailable")

    assert check(
        "The motor is active.",
        "The motor is active.",
        semantic_scorer=Broken(),
        semantic_required=True,
    )
    assert not check(
        "Organization earnings rose.",
        "Company revenue increased.",
        semantic_scorer=Broken(),
        semantic_required=True,
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "name", ["entailment_threshold", "contradiction_threshold", "semantic_margin"]
)
@pytest.mark.parametrize("value", [float("nan"), -1, 2, True])
def test_invalid_thresholds_fail_closed(check, name, value):
    assert not check("The motor is active.", "The motor is active.", **{name: value})


@pytest.mark.contract
@pytest.mark.parametrize(
    "score,expected",
    [
        (NLIScore(0.68, 0.30, 0.02), True),
        (NLIScore(0.679, 0.301, 0.02), False),
        (NLIScore(0.04, 0.92, 0.04), False),
        (NLIScore(0.02, 0.03, 0.95), False),
        (NLIScore(0.7, 0.34, 0), False),
        (NLIScore(float("inf"), 0, 0), False),
        (NLIScore(True, 0, 0), False),
    ],
)
def test_nli_decisions_and_probability_validation(check, score, expected):
    assert (
        check(
            "Organization earnings rose substantially.",
            "Company revenue increased significantly.",
            semantic_scorer=Scorer(score),
            semantic_required=True,
        )
        is expected
    )


@pytest.mark.contract
def test_neutral_cannot_be_winner_with_lower_entailment_threshold(check):
    assert not check(
        "Organization earnings rose substantially.",
        "Company revenue increased significantly.",
        semantic_scorer=Scorer(NLIScore(0.4, 0.55, 0.05)),
        entailment_threshold=0.3,
        semantic_margin=0.2,
    )


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["missing", "crash", "timeout", "long"])
def test_real_adapter_failure_integrates_with_safe_parser_fallback(
    monkeypatch, failure
):
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace

    from src.rag.retrieval import citation_nli

    scorer = CitationNLIScorer(
        model_name="" if failure == "missing" else "fake", max_length=64
    )
    release = threading.Event()
    if failure == "crash":

        def crash(_pairs):
            raise RuntimeError("simulated inference crash")

        monkeypatch.setattr(scorer, "_score_pairs", crash)
    elif failure == "timeout":
        monkeypatch.setattr(citation_nli, "_SCORING_TIMEOUT_SECONDS", 0.01)

        def blocked(_pairs):
            release.wait(2)
            return None

        monkeypatch.setattr(scorer, "_score_pairs", blocked)
    elif failure == "long":
        scorer._tokenizer = lambda *args, **kwargs: {"input_ids": [[1] * 65]}
        scorer._model = object()
        scorer._torch = SimpleNamespace(inference_mode=nullcontext)
        scorer._label_indices = {"entailment": 0, "neutral": 1, "contradiction": 2}
    try:
        for claim, evidence, expected in [
            ("The motor is active.", "The motor is active.", True),
            ("Organization earnings rose.", "Company revenue increased.", False),
        ]:
            payload = {
                "answer": claim,
                "claim_citations": [
                    {
                        "claim": claim,
                        "evidence_spans": [{"source_id": "S1", "quote": evidence}],
                    }
                ],
            }
            _, citations = parse_grounded_response(
                json.dumps(payload),
                [{"source_id": "S1", "content": evidence}],
                require_claim_spans=True,
                semantic_scorer=scorer,
                semantic_required=True,
            )
            assert bool(citations) is expected
    finally:
        release.set()
        assert scorer._worker_lock.acquire(timeout=1)
        scorer._worker_lock.release()


@pytest.mark.integration
@pytest.mark.parametrize(
    "answer",
    [
        "The motor is active. The valve is closed.",
        "موتور فعال است. شیر بسته است.",
        "The motor is active. شیر بسته است.",
    ],
)
def test_multi_claim_mapping_and_unsupported_claim(answer):
    first, second = _claims(answer)
    sources = [
        {"source_id": "S1", "page": 1, "content": first},
        {"source_id": "S2", "page": 2, "content": second},
    ]
    mappings = [
        {"claim": claim, "evidence_spans": [{"source_id": sid, "quote": claim}]}
        for claim, sid in [(first, "S1"), (second, "S2")]
    ]
    payload = {"answer": answer, "claim_citations": mappings}
    _, selected = parse_grounded_response(
        json.dumps(payload), sources, require_claim_spans=True
    )
    assert len(selected) == 2
    for citation in selected:
        span = citation["claim_spans"][0]
        assert answer[span["answer_start"] : span["answer_end"]] == span["claim"]
        assert citation["content"][span["start"] : span["end"]] == span["quote"]
    payload["claim_citations"] = mappings[:1]
    _, selected = parse_grounded_response(
        json.dumps(payload), sources, require_claim_spans=True
    )
    assert selected == []


@pytest.mark.unit
@pytest.mark.parametrize("infer", [False, True])
def test_repeated_claims_keep_distinct_answer_offsets(infer):
    claim = "The motor is active."
    answer = claim + " " + claim
    verify = infer_verified_answer_citations if infer else verify_answer_citations
    result = verify(answer, [{"source_id": "S1", "content": claim}])
    assert result.verified
    assert [span["answer_start"] for span in result.claim_support] == [
        0,
        len(claim) + 1,
    ]


@pytest.mark.integration
def test_legacy_source_markup_emits_real_claim_spans():
    claim = "The motor is active."
    answer, citations = parse_grounded_response(
        claim + " " + claim + " <used_sources>S1</used_sources>",
        [{"source_id": "S1", "page": 3, "content": claim}],
    )
    assert len(citations[0]["claim_spans"]) == 2
    for span in citations[0]["claim_spans"]:
        assert answer[span["answer_start"] : span["answer_end"]] == claim
        assert span["quote"] == claim
        assert span["page"] == 3
