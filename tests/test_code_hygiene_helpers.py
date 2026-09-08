from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.jsonl import load_jsonl_rows, write_jsonl_atomic
from src.utils.language import detect_language_family


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "unknown"),
        ("این یک متن فارسی است", "fa"),
        ("This is an English sentence", "en"),
        ("گزارش annual report سال مالی", "mixed"),
    ],
)
def test_detect_language_family(text: str, expected: str) -> None:
    assert detect_language_family(text) == expected


def test_jsonl_round_trip_and_unique_key_validation(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "rows.jsonl"
    rows = [{"id": "a", "text": "فارسی"}, {"id": "b", "text": "English"}]

    write_jsonl_atomic(path, rows)

    assert load_jsonl_rows(path, unique_key="id", require_rows=True) == rows
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_jsonl_loader_reports_physical_line_for_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text('\n{"id": "ok"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"broken\.jsonl:3"):
        load_jsonl_rows(path)


def test_jsonl_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.jsonl"
    path.write_text(
        "\n".join(json.dumps({"id": "same"}) for _ in range(2)),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing/duplicate id"):
        load_jsonl_rows(path, unique_key="id")
