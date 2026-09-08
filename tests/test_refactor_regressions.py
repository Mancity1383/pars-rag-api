"""Regression tests for operational refactoring boundaries."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from src.rag.ingestion import env_setup, spreadsheet_type_converter
from src.rag.retrieval import quality

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_path_configuration_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", "existing")

    env_setup._append_to_path(str(tmp_path))
    configured = env_setup.os.environ["PATH"]
    env_setup._append_to_path(str(tmp_path))

    assert env_setup.os.environ["PATH"] == configured
    assert configured.split(env_setup.os.pathsep).count(str(tmp_path)) == 1


def test_tesseract_configuration_replaces_empty_dotenv_prefix(
    monkeypatch,
    tmp_path,
):
    install = tmp_path / "Tesseract-OCR"
    tessdata = install / "tessdata"
    tessdata.mkdir(parents=True)
    executable = install / "tesseract.exe"
    executable.write_bytes(b"test executable")
    (tessdata / "fas.traineddata").write_bytes(b"language data")
    fake_binding = SimpleNamespace(tesseract_cmd="tesseract")
    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(pytesseract=fake_binding),
    )
    monkeypatch.setenv("TESSERACT_CMD", str(executable))
    monkeypatch.setenv("TESSDATA_PREFIX", "")

    resolved_executable, resolved_tessdata = env_setup.configure_tesseract()

    assert resolved_executable == str(executable)
    assert resolved_tessdata == str(tessdata)
    assert env_setup.os.environ["TESSDATA_PREFIX"] == str(tessdata)
    assert fake_binding.tesseract_cmd == str(executable)


def test_cuda_environment_is_set_before_torch_device_inspection(
    monkeypatch,
):
    events = []

    class FakeCuda:
        @staticmethod
        def is_available():
            events.append(env_setup.os.environ.get("CUDA_VISIBLE_DEVICES"))
            return False

    fake_torch = SimpleNamespace(
        cuda=FakeCuda(),
        set_num_threads=lambda count: events.append(count),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    env_setup.configure_environment()

    assert events[0] == "0"
    assert events[-1] == 4


def test_invalid_spreadsheet_vocabulary_is_logged(monkeypatch, tmp_path):
    config_path = tmp_path / "vocabulary.json"
    config_path.write_text("{invalid json", encoding="utf-8")
    warnings = []
    fake_logger = SimpleNamespace(
        warning=lambda event, **details: warnings.append((event, details)),
        info=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(spreadsheet_type_converter, "logger", fake_logger)

    result = spreadsheet_type_converter._load_vocabulary_config(config_path)

    assert result == {}
    assert warnings[0][0] == "spreadsheet_vocabulary_config_load_failed"
    assert warnings[0][1]["path"] == str(config_path)


def test_dedup_avoids_all_pairs_for_disjoint_fingerprints(monkeypatch):
    calls = 0
    original_jaccard = quality._jaccard

    def counting_jaccard(left, right):
        nonlocal calls
        calls += 1
        return original_jaccard(left, right)

    monkeypatch.setattr(quality, "_jaccard", counting_jaccard)
    chunks = [
        {
            "id": f"chunk-{index}",
            "content": chr(0x4E00 + index) * 20,
            "document_id": f"document-{index}",
            "page_number": 1,
        }
        for index in range(100)
    ]

    kept, removed = quality.deduplicate_chunks(chunks)

    assert len(kept) == 100
    assert removed == []
    assert calls < 100
