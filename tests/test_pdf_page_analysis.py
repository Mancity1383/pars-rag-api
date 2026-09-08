from types import SimpleNamespace

import pytest

from src.rag.ingestion.pdf_page_analysis import (
    _is_toc_page,
    _looks_like_spatial_toc,
    _unicode_integer,
)

pytestmark = pytest.mark.unit


def _numbered_page(*, dense_form: bool):
    class Page:
        rect = SimpleNamespace(width=600.0, height=800.0)

        def get_text(self, mode, sort=True):
            assert mode == "words"
            words = []
            for index, y in enumerate((100.0, 160.0, 220.0), start=1):
                words.append((30.0, y, 45.0, y + 10, f"{index}.", 0, 0, 0))
                words.append((530.0, y, 550.0, y + 10, str(index + 9), 0, 0, 0))
            return words

        def get_drawings(self):
            return [{} for _ in range(40)] if dense_form else []

        def find_tables(self):
            return SimpleNamespace(
                tables=[SimpleNamespace(cells=[(0, 0, 1, 1)] * 18)]
            )

    return Page()


def test_spatial_toc_vetoes_dense_numbered_forms():
    assert not _looks_like_spatial_toc(_numbered_page(dense_form=True))


def test_spatial_toc_still_detects_unruled_numbered_navigation():
    assert _looks_like_spatial_toc(_numbered_page(dense_form=False))


def test_long_numbered_form_is_not_textually_misclassified_as_contents():
    form_lines = [f"Question {index}: household field" for index in range(1, 156)]
    form_lines.extend(
        [
            "Farming ........................1",
            "Horticulture ...................2",
            "Livestock ......................3",
            "Greenhouse .....................4",
            "None ...........................5",
        ]
    )

    assert not _is_toc_page("\n".join(form_lines))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("۱۲۳", 123),
        ("١٢٣", 123),
        ("42.", 42),
        (42, 42),
        (None, None),
        (3.5, None),
        ("not-a-page", None),
    ],
)
def test_unicode_integer_accepts_both_digit_sets_and_rejects_invalid_values(
    value, expected
):
    assert _unicode_integer(value) == expected
