"""Comprehensive tests for FarsNetLexicon and Persian morphological deterministic planner."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.rag.retrieval.text_to_sql.deterministic_planner import (
    _deterministic_plan,
    _explicit_order_direction,
    _persian_semantic_status,
)
from src.rag.retrieval.text_to_sql.farsnet_lexicon import FarsNetLexicon
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource

pytestmark = [pytest.mark.unit, pytest.mark.persian]


def test_farsnet_lexicon_builtin_synsets():
    """Verify built-in relational synsets provide synonyms without external file."""
    lexicon = FarsNetLexicon.from_builtin()
    stats = lexicon.stats()
    assert stats.words > 0
    assert stats.synsets > 0

    # Test aggregate synonyms
    avg_synonyms = lexicon.synonyms("میانگین")
    assert "متوسط" in avg_synonyms or "معدل" in avg_synonyms

    sum_synonyms = lexicon.synonyms("مجموع")
    assert "جمع" in sum_synonyms or "جمع کل" in sum_synonyms

    # Test sorting synonyms
    asc_synonyms = lexicon.synonyms("صعودی")
    assert "افزایشی" in asc_synonyms or "از کم به زیاد" in asc_synonyms


def test_farsnet_lexicon_cache_roundtrip():
    """Verify exporting and reloading from normalized JSON cache."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_file = Path(tmp_dir) / "test_farsnet.cache.json"
        lexicon = FarsNetLexicon.from_pairs([
            ("synset_1", "آمار"),
            ("synset_1", "داده"),
            ("synset_1", "اطلاعات"),
            ("synset_2", "فروش"),
            ("synset_2", "عرضه"),
        ])
        lexicon.to_cache(cache_file)
        assert cache_file.exists()

        reloaded = FarsNetLexicon.load(cache_file)
        assert "اطلاعات" in reloaded.synonyms("آمار")
        assert "عرضه" in reloaded.synonyms("فروش")


def test_farsnet_lexicon_json_and_tsv_parsing():
    """Verify parsing JSON and TSV FarsNet exports."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tsv_file = Path(tmp_dir) / "farsnet.tsv"
        tsv_file.write_text(
            "synset_id\tlemma\n"
            "s1\tتعداد\n"
            "s1\tشمار\n"
            "s1\tشمارش\n"
            "s2\tسود\n"
            "s2\tمنفعت\n",
            encoding="utf-8",
        )
        lex_tsv = FarsNetLexicon.load(tsv_file)
        assert "شمارش" in lex_tsv.synonyms("تعداد")
        assert "منفعت" in lex_tsv.synonyms("سود")

        json_file = Path(tmp_dir) / "farsnet.json"
        json_file.write_text(
            json.dumps({
                "synsets": [
                    {"synset_id": "s10", "lemmas": ["هزینه", "مخارج", "خرج"]},
                ]
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        lex_json = FarsNetLexicon.load(json_file)
        assert "مخارج" in lex_json.synonyms("هزینه")


def test_colloquial_persian_list_cues():
    """Verify colloquial cues like 'نشون بده', 'بیار', 'برگردون' trigger list/lookup."""
    columns = [
        SchemaColumn(name="نام", normalized="نام", samples=["علی", "مریم"]),
        SchemaColumn(name="شهر", normalized="شهر", samples=["تهران", "شیراز"]),
    ]
    sources = [
        SpreadsheetSource(
            key="src1",
            document_id="d1",
            filename="data.xlsx",
            sheet_name="Sheet1",
            table_id="",
            columns={"نام", "شهر"},
            profiles={col.name: col for col in columns},
        )
    ]

    # "بیار"
    plan1 = _deterministic_plan("نام علی رو بیار", columns, sources)
    assert plan1 is not None
    assert plan1.intent == "lookup"
    assert len(plan1.filters) == 1
    assert plan1.filters[0].column == "نام"
    assert plan1.filters[0].value == "علی"

    # "نشون بده"
    plan2 = _deterministic_plan("رکورد مریم رو نشون بده", columns, sources)
    assert plan2 is not None
    assert plan2.intent == "lookup"
    assert plan2.filters[0].value == "مریم"


def test_persian_aggregate_synonyms_planning():
    """Verify aggregate operations with varied Persian synonyms (معدل, متوسط, حاصل جمع, شمارش)."""
    columns = [
        SchemaColumn(name="شعبه", normalized="شعبه", samples=["مرکزی", "شمال"]),
        SchemaColumn(name="حقوق", normalized="حقوق", numeric_count=10, value_count=10),
        SchemaColumn(name="فروش", normalized="فروش", numeric_count=10, value_count=10),
    ]

    # "معدل حقوق" -> avg
    plan_avg = _deterministic_plan("معدل حقوق را حساب کن", columns)
    assert plan_avg is not None
    assert plan_avg.intent == "aggregate"
    assert plan_avg.metrics[0].ad_hoc.operation == "avg"
    assert plan_avg.metrics[0].ad_hoc.column == "حقوق"

    # "متوسط فروش" -> avg
    plan_avg2 = _deterministic_plan("متوسط فروش چقدر است", columns)
    assert plan_avg2 is not None
    assert plan_avg2.metrics[0].ad_hoc.operation == "avg"
    assert plan_avg2.metrics[0].ad_hoc.column == "فروش"

    # "حاصل جمع فروش" -> sum
    plan_sum = _deterministic_plan("حاصل جمع فروش", columns)
    assert plan_sum is not None
    assert plan_sum.metrics[0].ad_hoc.operation == "sum"
    assert plan_sum.metrics[0].ad_hoc.column == "فروش"


def test_persian_numeric_range_and_comparison_syntax():
    """Verify Persian range patterns 'از 10 تا 20', 'بین 10 و 20', and 'حداقل'."""
    columns = [
        SchemaColumn(name="سن", normalized="سن", numeric_count=10, value_count=10),
        SchemaColumn(name="نام", normalized="نام", samples=["رضا"]),
    ]

    # "از ۲۰ تا ۴۰"
    plan_range = _deterministic_plan("افراد با سن از ۲۰ تا ۴۰", columns)
    assert plan_range is not None
    assert plan_range.intent == "comparison"
    assert len(plan_range.filters) == 1
    assert plan_range.filters[0].operator == "between"
    assert plan_range.filters[0].value == "20"
    assert plan_range.filters[0].second_value == "40"

    # "حداقل سن ۲۵"
    plan_gte = _deterministic_plan("افراد با حداقل سن ۲۵", columns)
    assert plan_gte is not None
    assert plan_gte.filters[0].operator == "gte"
    assert plan_gte.filters[0].value == "25"

    # "دست کم سن ۳۰"
    plan_gte2 = _deterministic_plan("افراد با دست‌کم سن ۳۰", columns)
    assert plan_gte2 is not None
    assert plan_gte2.filters[0].operator == "gte"
    assert plan_gte2.filters[0].value == "30"


def test_persian_ordering_and_argmax_argmin():
    """Verify sorting idioms like 'از کم به زیاد', 'از زیاد به کم', 'صعودی', 'بیشترین'."""
    columns = [
        SchemaColumn(name="نمره", normalized="نمره", numeric_count=10, value_count=10),
        SchemaColumn(name="نام", normalized="نام", samples=["علی"]),
    ]

    # "بیشترین نمره رو بیار" -> Argmax (intent=list, order_by desc, limit 1)
    plan_max = _deterministic_plan("بیشترین نمره رو بیار", columns)
    assert plan_max is not None
    assert plan_max.intent == "list"
    assert plan_max.order_by[0].column == "نمره"
    assert plan_max.order_by[0].direction == "desc"
    assert plan_max.limit == 1

    # "کمترین نمره" -> Argmin (intent=list, order_by asc, limit 1)
    plan_min = _deterministic_plan("کمترین نمره رو نشون بده", columns)
    assert plan_min is not None
    assert plan_min.intent == "list"
    assert plan_min.order_by[0].direction == "asc"

    # Direction helpers
    assert _explicit_order_direction("مرتب شده از کم به زیاد") == "asc"
    assert _explicit_order_direction("مرتب شده از زیاد به کم") == "desc"
    assert _explicit_order_direction("به صورت افزایشی") == "asc"
    assert _explicit_order_direction("به صورت کاهشی") == "desc"


def test_persian_group_by_markers():
    """Verify group by markers like 'به تفکیک', 'بر اساس', 'به ازای هر'."""
    columns = [
        SchemaColumn(name="واحد", normalized="واحد", samples=["فنی", "مالی"]),
        SchemaColumn(name="هزینه", normalized="هزینه", numeric_count=10, value_count=10),
    ]

    # "مجموع هزینه به تفکیک واحد"
    plan1 = _deterministic_plan("مجموع هزینه به تفکیک واحد", columns)
    assert plan1 is not None
    assert plan1.intent == "aggregate"
    assert plan1.group_by == ["واحد"]
    assert plan1.metrics[0].ad_hoc.operation == "sum"

    # "میانگین هزینه بر اساس واحد"
    plan2 = _deterministic_plan("میانگین هزینه بر اساس واحد", columns)
    assert plan2 is not None
    assert plan2.group_by == ["واحد"]
    assert plan2.metrics[0].ad_hoc.operation == "avg"


def test_persian_semantic_status_diagnostic():
    """Verify diagnostic status dictionary."""
    status = _persian_semantic_status()
    assert isinstance(status, dict)
    assert "hazm_available" in status
    assert "farsnet_available" in status
    assert status["farsnet_available"] is True
    assert status["farsnet_words"] > 0
