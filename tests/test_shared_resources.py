"""Regression coverage for canonical regex and lexical resources."""

import pytest

from src.services.oracle_contracts import (
    ORACLE_LOB_TYPES,
    SQL_IDENTIFIER_PATTERN,
    VECTOR_INFO_PATTERN,
)
from src.utils.lexical_resources import (
    CITATION_OVERLAP_STOPWORDS,
    EVALUATION_OVERLAP_STOPWORDS,
    TEXT_ANALYSIS_ENGLISH_STOPWORDS,
)
from src.utils.text_patterns import (
    ALPHA_WORD_PATTERN,
    ARABIC_PRESENTATION_FORM_PATTERN,
    ARABIC_SCRIPT_PATTERN,
    HEADING_TERMINAL_PATTERN,
    REPEATED_GLYPH_PATTERN,
)


def test_shared_word_and_script_patterns_are_multilingual():
    assert ALPHA_WORD_PATTERN.findall("alpha 123 فارسی test_2") == [
        "alpha",
        "فارسی",
        "test",
    ]
    presentation_form = "\ufe8d"
    assert ARABIC_PRESENTATION_FORM_PATTERN.search(presentation_form)
    assert ARABIC_SCRIPT_PATTERN.search("ی")
    assert ARABIC_SCRIPT_PATTERN.search(presentation_form)


@pytest.mark.parametrize("terminal", [".", "!", "؟", "؛", "۔", "。", "！", "？"])
def test_heading_terminal_policy_is_canonical(terminal):
    assert HEADING_TERMINAL_PATTERN.search(f"عنوان{terminal}")


def test_repeated_glyph_pattern_keeps_normal_text_and_rejects_noise():
    assert not REPEATED_GLYPH_PATTERN.search("متن سالم - section 2")
    assert REPEATED_GLYPH_PATTERN.search("----------")
    assert REPEATED_GLYPH_PATTERN.search("aaaaaaaa")


def test_stopword_profiles_share_cores_without_losing_local_policy():
    assert {"the", "and", "از", "برای"} <= EVALUATION_OVERLAP_STOPWORDS
    assert {"the", "and", "از", "برای"} <= CITATION_OVERLAP_STOPWORDS
    assert "does" in EVALUATION_OVERLAP_STOPWORDS
    assert "does" not in CITATION_OVERLAP_STOPWORDS
    assert "شده" in CITATION_OVERLAP_STOPWORDS
    assert "شده" not in EVALUATION_OVERLAP_STOPWORDS
    assert {"what", "which", "how", "about"} <= TEXT_ANALYSIS_ENGLISH_STOPWORDS


def test_oracle_identifier_vector_and_lob_contracts_are_canonical():
    assert SQL_IDENTIFIER_PATTERN.fullmatch("document_chunks")
    assert SQL_IDENTIFIER_PATTERN.fullmatch("IDX$1")
    assert not SQL_IDENTIFIER_PATTERN.fullmatch("document-chunks")
    assert not SQL_IDENTIFIER_PATTERN.fullmatch("1document_chunks")

    vector = VECTOR_INFO_PATTERN.fullmatch("VECTOR(1024, FLOAT32)")
    assert vector and vector.groups() == ("1024", "FLOAT32")
    assert set(ORACLE_LOB_TYPES) == {"BLOB", "CLOB", "NCLOB"}
    with pytest.raises(TypeError):
        ORACLE_LOB_TYPES["OTHER"] = object()
