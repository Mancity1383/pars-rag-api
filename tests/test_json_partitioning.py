"""Unit tests for JSON partitioning and key-value flattening."""

import json

import pytest

from src.rag.ingestion.utils import partition_json_file

pytestmark = [pytest.mark.unit]


def test_nested_json_is_indexed_without_dataset_specific_field_names(tmp_path):
    source = [
        {
            "product": {"name": "سامانه مدیریت اسناد", "version": 3},
            "availability": True,
            "tags": ["سازمانی", "جستجو"],
            "metadata": {"owner": "واحد فناوری"},
        }
    ]
    json_path = tmp_path / "catalog.json"
    json_path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")

    elements = partition_json_file(str(json_path))

    assert len(elements) == 1
    text = elements[0].text
    assert "product.name: سامانه مدیریت اسناد" in text
    assert "product.version: 3" in text
    assert "tags[1]: جستجو" in text or "tags[0]" in text
    assert "metadata.owner: واحد فناوری" in text


def test_root_object_json_partitioning(tmp_path):
    source = {"title": "گزارش سالانه", "year": 1402, "active": False, "notes": None}
    json_path = tmp_path / "root_object.json"
    json_path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")

    elements = partition_json_file(str(json_path))
    assert len(elements) >= 1
    full_text = " ".join(e.text for e in elements)
    assert "title: گزارش سالانه" in full_text
    assert "year: 1402" in full_text


def test_empty_json_object_and_list_handling(tmp_path):
    json_path = tmp_path / "empty.json"
    json_path.write_text("{}", encoding="utf-8")
    elements = partition_json_file(str(json_path))
    assert isinstance(elements, list)

    list_path = tmp_path / "empty_list.json"
    list_path.write_text("[]", encoding="utf-8")
    elements_list = partition_json_file(str(list_path))
    assert isinstance(elements_list, list)


def test_json_special_key_characters_and_unicode(tmp_path):
    source = {"کلید خاص": "مقدار ۱", "path/key.name": "ارزش", "items[0]": "تست"}
    json_path = tmp_path / "special_keys.json"
    json_path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")

    elements = partition_json_file(str(json_path))
    assert len(elements) >= 1
    full_text = " ".join(e.text for e in elements)
    assert "کلید خاص: مقدار ۱" in full_text


def test_invalid_json_fallback_handling(tmp_path):
    json_path = tmp_path / "invalid.json"
    json_path.write_text("{invalid json content:", encoding="utf-8")
    elements = partition_json_file(str(json_path))
    # Must fallback gracefully to text element rather than throwing uncaught JSONDecodeError
    assert len(elements) >= 1
    assert "invalid json content" in elements[0].text
