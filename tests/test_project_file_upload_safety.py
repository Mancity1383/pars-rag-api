from __future__ import annotations

import io

import pytest
from fastapi import HTTPException

from src.routes.projectFilesRoutes import (
    _copy_upload_stream,
    _safe_upload_path,
    _validated_upload_filename,
)


def test_upload_copy_stream_preserves_content_at_exact_limit(tmp_path):
    target = tmp_path / "nested" / "document.pdf"
    payload = b"%PDF-1.7\n" + b"x" * 1024

    size, collected = _copy_upload_stream(
        io.BytesIO(payload),
        target,
        max_bytes=len(payload),
        collect_content=True,
    )

    assert size == len(payload)
    assert collected == payload
    assert target.read_bytes() == payload


def test_upload_copy_stream_rejects_oversize_and_removes_partial_file(tmp_path):
    target = tmp_path / "oversize.pdf"

    with pytest.raises(OverflowError, match="exceeds"):
        _copy_upload_stream(
            io.BytesIO(b"123456"),
            target,
            max_bytes=5,
            collect_content=False,
        )

    assert not target.exists()


def test_safe_upload_path_rejects_escape_from_storage_root(tmp_path):
    with pytest.raises(HTTPException) as exc_info:
        _safe_upload_path(str(tmp_path), "../outside.pdf")

    assert exc_info.value.status_code == 400


def test_safe_upload_path_accepts_nested_storage_key(tmp_path):
    target = _safe_upload_path(
        str(tmp_path),
        "projects/00000000-0000-0000-0000-000000000001/documents/file.pdf",
    )

    assert target.is_relative_to(tmp_path.resolve())


@pytest.mark.parametrize(
    "filename",
    [
        "report.a/../../target",
        "report.\\..\\target",
        "report.pdf\nforged-log-entry",
        "../target.pdf",
        "folder\\target.pdf",
        "invoice\u202egnp.exe.pdf",
        "x" * 256,
    ],
)
def test_upload_filename_rejects_path_or_control_payloads(filename):
    with pytest.raises(HTTPException) as exc_info:
        _validated_upload_filename(filename)

    assert exc_info.value.status_code == 400


def test_upload_filename_accepts_normal_mixed_script_name():
    filename, extension = _validated_upload_filename("گزارش نهایی-1404.PDF")

    assert filename == "گزارش نهایی-1404.PDF"
    assert extension == "pdf"
