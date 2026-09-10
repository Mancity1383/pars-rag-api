"""Unit and contract tests for answer citation verification."""

import json

import pytest

from src.rag.retrieval.citation_nli import NLIScore
from src.rag.retrieval.citation_verifier import verify_answer_citations
from src.rag.retrieval.grounded_prompt import parse_grounded_response

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_conversational_intro_persian_passes_verification():
    answer = """بر اساس مستندات ارائه شده:
سرعت چرخش موتور ۱۲۰۰ دور در دقیقه است."""
    citations = [
        {
            "source_id": "doc_1",
            "content": "سرعت چرخش موتور ۱۲۰۰ دور در دقیقه است.",
        }
    ]
    res = verify_answer_citations(answer, citations)
    assert res.verified is True
    assert len(res.citations) == 1
    assert res.unsupported_claims == []


def test_conversational_intro_english_passes_verification():
    answer = """Based on the provided documents:
The operating frequency is 50Hz for all units."""
    citations = [
        {
            "source_id": "doc_2",
            "content": "The operating frequency is 50Hz for all units.",
        }
    ]
    res = verify_answer_citations(answer, citations)
    assert res.verified is True
    assert len(res.citations) == 1
    assert res.unsupported_claims == []


def test_unsupported_factual_claim_fails_closed():
    answer = """بر اساس مستندات ارائه شده:
سرعت چرخش موتور ۹۹۹۹ دور در دقیقه است."""
    citations = [
        {
            "source_id": "doc_1",
            "content": "سرعت چرخش موتور ۱۲۰۰ دور در دقیقه است.",
        }
    ]
    res = verify_answer_citations(answer, citations)
    assert res.verified is False
    assert len(res.unsupported_claims) == 1


def test_persian_zwnj_compound_words_verified():
    answer = "این سامانه پیاده‌سازی می‌شود."
    citations = [
        {
            "source_id": "doc_3",
            "content": "این سامانه به سرعت پیاده‌سازی می‌شود و در دسترس قرار می‌گیرد.",
        }
    ]
    res = verify_answer_citations(answer, citations)
    assert res.verified is True
    assert res.unsupported_claims == []


def test_empty_citations_fails_closed_when_facts_claimed():
    answer = "دمای هسته ۴۵ درجه سانتیگراد است."
    res = verify_answer_citations(answer, [])
    assert res.verified is False
    assert len(res.unsupported_claims) > 0


def test_framing_prefix_cannot_hide_an_unsupported_claim():
    answer = """Based on the provided documents, the machine is safe.
The operating frequency is 50Hz."""
    citations = [
        {
            "source_id": "doc_1",
            "content": "The operating frequency is 50Hz.",
        }
    ]

    result = verify_answer_citations(answer, citations)

    assert result.verified is False
    assert result.unsupported_claims == [
        "Based on the provided documents, the machine is safe."
    ]


def test_colon_does_not_turn_a_factual_statement_into_framing():
    answer = """The machine is safe:
The operating frequency is 50Hz."""
    citations = [
        {
            "source_id": "doc_1",
            "content": "The operating frequency is 50Hz.",
        }
    ]

    result = verify_answer_citations(answer, citations)

    assert result.verified is False
    assert result.unsupported_claims == ["The machine is safe:"]


@pytest.mark.parametrize(
    ("answer", "evidence"),
    [
        ("The motor is not active.", "The motor is active."),
        ("موتور فعال نیست.", "موتور فعال است."),
        ("The motor temperature is 12.", "The motor pressure is 12."),
        ("دمای موتور ۱۲ است.", "فشار موتور ۱۲ است."),
        ("Pressure is 12 psi.", "Pressure is 12 bar."),
        ("Revenue is 1,200 dollars.", "Revenue is 1.200 dollars."),
    ],
)
def test_semantic_or_numeric_contradictions_fail_closed(answer, evidence):
    result = verify_answer_citations(
        answer,
        [{"source_id": "S1", "content": evidence}],
    )

    assert result.verified is False
    assert result.unsupported_claims == [answer]


def test_unrelated_negated_sentence_does_not_block_supported_positive_claim():
    result = verify_answer_citations(
        "The motor is active.",
        [
            {
                "source_id": "S1",
                "content": "The valve is not active. The motor is active.",
            }
        ],
    )

    assert result.verified is True


def test_duplicate_or_malformed_source_records_fail_closed():
    duplicate = verify_answer_citations(
        "The pressure is 12 bar.",
        [
            {"source_id": "S1", "content": "The pressure is 12 bar."},
            {"source_id": "s1", "content": "The pressure is 99 bar."},
        ],
    )
    malformed = verify_answer_citations(
        "The pressure is 12 bar.",
        [None],
    )

    assert duplicate.verified is False
    assert duplicate.rejected_source_ids == ["s1"]
    assert malformed.verified is False
    assert malformed.rejected_source_ids == ["<invalid-citation>"]


def test_required_source_id_string_is_treated_as_one_id_not_characters():
    result = verify_answer_citations(
        "The pressure is 12 bar.",
        [
            {
                "source_id": "S1",
                "content": "The pressure is 12 bar.",
                "required_source_ids": "S1",
            }
        ],
    )

    assert result.verified is True


def test_every_required_source_must_individually_support_atomic_result():
    result = verify_answer_citations(
        "The combined total is 30.",
        [
            {
                "source_id": "S1",
                "content": "The combined total is 30.",
                "required_source_ids": ["S1", "S2"],
            },
            {
                "source_id": "S2",
                "content": "Unrelated source row.",
                "required_source_ids": ["S1", "S2"],
            },
        ],
    )

    assert result.verified is False
    assert result.rejected_source_ids == ["s2"]


def test_number_must_be_associated_with_the_claimed_attribute_clause():
    cases = [
        (
            "The motor temperature is 12.",
            "The motor temperature was monitored, and the motor pressure was 12.",
        ),
        (
            "دمای موتور ۱۲ است.",
            "دمای موتور پایش شد، و فشار موتور ۱۲ بود.",
        ),
    ]

    for claim, evidence in cases:
        result = verify_answer_citations(
            claim,
            [{"source_id": "S1", "content": evidence}],
        )
        assert result.verified is False


def test_exact_phrase_matching_respects_word_boundaries_in_persian():
    result = verify_answer_citations(
        "سامانه فعال است.",
        [{"source_id": "S1", "content": "سامانه غیرفعال است."}],
    )

    assert result.verified is False


def test_malformed_required_source_value_fails_closed_without_crashing():
    result = verify_answer_citations(
        "The pressure is 12 bar.",
        [
            {
                "source_id": "S1",
                "content": "The pressure is 12 bar.",
                "required_source_ids": 2,
            }
        ],
    )

    assert result.verified is False
    assert result.rejected_source_ids == ["2"]


def test_cross_script_translation_stays_unverified_without_semantic_entailment():
    result = verify_answer_citations(
        "فشار سیستم ۱۲ بار است.",
        [{"source_id": "S1", "content": "The system pressure is 12 bar."}],
    )

    assert result.verified is False
    assert result.unsupported_claims == ["فشار سیستم ۱۲ بار است."]


class _FixedSemanticScorer:
    def __init__(self, score):
        self.score = score

    def score_pairs(self, pairs):
        return [self.score for _pair in pairs]


def test_strong_paraphrase_is_accepted_with_exact_span_and_entailment():
    evidence = "The company reported a significant increase in revenue."
    claim = "Organization earnings rose substantially."
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.91, 0.06, 0.03)),
        semantic_required=True,
    )

    assert result.verified is True
    assert result.claim_support[0]["start"] == 0
    assert result.claim_support[0]["end"] == len(evidence)


def test_english_evidence_supports_persian_claim_through_multilingual_nli():
    evidence = "The system pressure is 12 bar."
    claim = "فشار سیستم ۱۲ بار است."
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.88, 0.08, 0.04)),
        semantic_required=True,
    )

    assert result.verified is True


def test_complex_contradiction_vetoes_high_lexical_overlap():
    evidence = "The supplier delivered the order before the deadline."
    claim = "The supplier delivered the order after the deadline."
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.03, 0.04, 0.93)),
        semantic_required=True,
    )

    assert result.verified is False
    assert result.unsupported_claims == [claim]


def test_multi_clause_list_claim_uses_the_complete_selected_span():
    evidence = (
        "The trilogy addresses torsion (alpha), aileron deflection (beta), "
        "and vertical deflection or flexure (h)."
    )
    claim = (
        "The three degrees of freedom addressed by the trilogy are torsion, "
        "aileron deflection, and vertical deflection or flexure."
    )
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.90, 0.07, 0.03)),
        semantic_required=True,
    )

    assert result.verified is True
    assert result.claim_support[0]["quote"] == evidence


def test_claim_mapping_rejects_quote_that_is_not_an_exact_source_span():
    claim = "The pressure is 12 bar."
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": "The pressure is exactly 12 bar."}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": claim}],
            }
        ],
        require_claim_spans=True,
    )

    assert result.verified is False
    assert result.rejected_source_ids == ["S1"]


def test_grounded_json_contract_returns_claim_level_span_metadata():
    evidence = "The system pressure is 12 bar."
    claim = "فشار سیستم ۱۲ بار است."
    payload = {
        "answer": claim,
        "claim_citations": [
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
    }

    answer, citations = parse_grounded_response(
        json.dumps(payload, ensure_ascii=False),
        [{"source_id": "S1", "content": evidence}],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.91, 0.06, 0.03)),
        semantic_required=True,
    )

    assert answer == claim
    assert citations[0]["claim_spans"][0]["quote"] == evidence


def test_strict_grounded_contract_rejects_legacy_source_only_output():
    answer, citations = parse_grounded_response(
        "The pressure is 12 bar. <used_sources>S1</used_sources>",
        [{"source_id": "S1", "content": "The pressure is 12 bar."}],
        require_claim_spans=True,
    )

    assert answer == "The pressure is 12 bar."
    assert citations == []


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("The pressure is 99 bar.", "The pressure is 12 bar."),
        ("The pressure is 12 psi.", "The pressure is 12 bar."),
        ("Device AX-99 is active.", "Device AX-12 is active."),
        ("Revenue increased by 20 percent.", "Revenue decreased by 20 percent."),
        ("درآمد ۲۰ درصد افزایش یافت.", "Revenue fell by 20 percent."),
    ],
)
def test_high_nli_entailment_cannot_override_hard_conflicts(claim, evidence):
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.98, 0.01, 0.01)),
        semantic_required=True,
    )

    assert result.verified is False


def test_high_nli_cannot_swap_values_between_attributes():
    claim = "The temperature is 12 and the pressure is 20."
    evidence = "The temperature is 20 and the pressure is 12."

    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.99, 0.005, 0.005)),
        semantic_required=True,
    )

    assert result.verified is False


def test_partial_compound_claim_is_not_accepted_by_one_supported_clause():
    claim = "The motor is active and the valve is closed."
    evidence = "The motor is active."

    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.98, 0.01, 0.01)),
        semantic_required=True,
    )

    assert result.verified is False


def test_invalid_nan_semantic_score_fails_closed():
    claim = "The pressure is 12 bar."
    evidence = claim
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(float("nan"), 0.0, 0.0)),
        semantic_required=True,
    )

    assert result.verified is False


def test_quote_cannot_cross_two_independent_excerpts():
    claim = "Alpha Beta."
    result = verify_answer_citations(
        claim,
        [
            {
                "source_id": "S1",
                "content": "Alpha",
                "excerpts": [
                    {"chunk_id": "c1", "content": "Alpha"},
                    {"chunk_id": "c2", "content": "Beta."},
                ],
            }
        ],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": "Alpha Beta."}],
            }
        ],
        require_claim_spans=True,
    )

    assert result.verified is False


def test_span_metadata_identifies_the_real_excerpt_and_chunk():
    claim = "The pressure is 12 bar."
    result = verify_answer_citations(
        claim,
        [
            {
                "source_id": "S1",
                "excerpts": [
                    {"chunk_id": "c1", "content": "Unrelated."},
                    {"chunk_id": "c2", "content": claim},
                ],
            }
        ],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": claim}],
            }
        ],
        require_claim_spans=True,
    )

    assert result.verified is True
    assert result.claim_support[0]["chunk_id"] == "c2"
    assert result.claim_support[0]["excerpt_index"] == 1
    assert result.claim_support[0]["answer_start"] == 0


def test_two_spans_jointly_support_one_claim_and_both_sources_are_retained():
    claim = "The pressure is 12 bar and the temperature is 40 C."
    pressure = "The pressure is 12 bar."
    temperature = "The temperature is 40 C."
    result = verify_answer_citations(
        claim,
        [
            {"source_id": "S1", "content": pressure},
            {"source_id": "S2", "content": temperature},
        ],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [
                    {"source_id": "S1", "quote": pressure},
                    {"source_id": "S2", "quote": temperature},
                ],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.94, 0.04, 0.02)),
        semantic_required=True,
    )

    assert result.verified is True
    assert {item["source_id"] for item in result.citations} == {"S1", "S2"}
    assert len(result.claim_support) == 2


def test_semantic_required_is_enforced_for_legacy_attribution_style():
    result = verify_answer_citations(
        "The motor is active.",
        [{"source_id": "S1", "content": "The motor is active."}],
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.02, 0.02, 0.96)),
        semantic_required=True,
    )

    assert result.verified is False


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Revenue was 1,200 dollars.", "Revenue was 1200 dollars."),
        ("Utilization was 50%.", "Utilization was 50 percent."),
        ("The frequency is 50Hz.", "The frequency is 50 Hz."),
    ],
)
def test_equivalent_number_and_measurement_formats_are_supported(claim, evidence):
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
    )

    assert result.verified is True


def test_multiword_temperature_units_do_not_collapse_to_degrees():
    claim = "The temperature is 12 degrees Celsius."
    evidence = "The temperature is 12 degrees Fahrenheit."
    result = verify_answer_citations(
        claim,
        [{"source_id": "S1", "content": evidence}],
        claim_attributions=[
            {
                "claim": claim,
                "evidence_spans": [{"source_id": "S1", "quote": evidence}],
            }
        ],
        require_claim_spans=True,
        semantic_scorer=_FixedSemanticScorer(NLIScore(0.99, 0.005, 0.005)),
        semantic_required=True,
    )

    assert result.verified is False
