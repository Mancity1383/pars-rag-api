"""Explicit process-environment setup for document ingestion."""

from __future__ import annotations

import glob
import os
import shutil

from src.config.logging import get_logger

logger = get_logger(__name__)


def _normalized_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(path.strip().strip('"')))


def _append_to_path(directory: str) -> None:
    """Append one existing directory to PATH exactly once."""
    if not directory or not os.path.isdir(directory):
        return
    normalized = _normalized_path(directory)
    current = os.environ.get("PATH", "")
    entries = {
        _normalized_path(entry) for entry in current.split(os.pathsep) if entry.strip()
    }
    if normalized in entries:
        return
    os.environ["PATH"] = f"{current}{os.pathsep}{directory}" if current else directory


def _clean_config_path(value: str | None) -> str:
    raw = (value or "").strip().strip('"')
    return os.path.abspath(os.path.expandvars(raw)) if raw else ""


def _first_existing_file(candidates) -> str:
    seen = set()
    for candidate in candidates:
        path = _clean_config_path(candidate)
        normalized = _normalized_path(path) if path else ""
        if path and normalized not in seen and os.path.isfile(path):
            return path
        if normalized:
            seen.add(normalized)
    return ""


def _tesseract_executable_candidates():
    yield os.getenv("TESSERACT_CMD", "")
    yield shutil.which("tesseract") or ""
    if os.name == "nt":
        for root in (
            os.getenv("ProgramFiles", r"C:\Program Files"),
            os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.getenv("LOCALAPPDATA", ""),
        ):
            if root:
                yield os.path.join(root, "Tesseract-OCR", "tesseract.exe")
        winget_pattern = os.path.expandvars(
            r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*Tesseract*\**\tesseract.exe"
        )
        yield from sorted(glob.glob(winget_pattern, recursive=True))
    else:
        yield "/usr/bin/tesseract"
        yield "/usr/local/bin/tesseract"


def _resolve_tessdata_candidate(value: str | None) -> str:
    path = _clean_config_path(value)
    for candidate in (path, os.path.join(path, "tessdata") if path else ""):
        if candidate and os.path.isdir(candidate) and glob.glob(
            os.path.join(candidate, "*.traineddata")
        ):
            return candidate
    return ""


def _tessdata_candidates(executable: str):
    yield os.getenv("TESSDATA_PREFIX", "")
    if executable:
        yield os.path.join(os.path.dirname(executable), "tessdata")
    yield "/usr/share/tesseract-ocr/5/tessdata"
    yield "/usr/share/tesseract-ocr/4.00/tessdata"
    yield "/usr/share/tessdata"


def configure_tesseract() -> tuple[str, str]:
    """Discover and configure a usable Tesseract executable and language data."""

    executable = _first_existing_file(_tesseract_executable_candidates())
    if executable:
        _append_to_path(os.path.dirname(executable))
        os.environ["TESSERACT_CMD"] = executable
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = executable
        except (ImportError, OSError, AttributeError) as exc:
            logger.warning(
                "tesseract_python_binding_configuration_failed",
                error=str(exc),
            )

    tessdata_directory = next(
        (
            resolved
            for candidate in _tessdata_candidates(executable)
            if (resolved := _resolve_tessdata_candidate(candidate))
        ),
        "",
    )
    if tessdata_directory:
        # Assignment is intentional. python-dotenv materializes `KEY=` as an
        # existing empty variable, for which setdefault would never apply.
        os.environ["TESSDATA_PREFIX"] = tessdata_directory
    elif not _resolve_tessdata_candidate(os.getenv("TESSDATA_PREFIX", "")):
        os.environ.pop("TESSDATA_PREFIX", None)

    return executable, tessdata_directory


def _configure_poppler() -> None:
    pattern = os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*Poppler*\*\Library\bin"
    )
    directories = sorted(glob.glob(pattern))
    if directories:
        _append_to_path(directories[0])


def _configure_torch() -> None:
    # Import only after CUDA/thread environment variables have been applied.
    try:
        import torch
    except ImportError as exc:
        logger.info("torch_not_available_skipping_device_setup", error=str(exc))
        return

    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(0)
        except (RuntimeError, ValueError) as exc:
            logger.warning("torch_cuda_device_setup_failed", error=str(exc))
    try:
        torch.set_num_threads(4)
    except RuntimeError as exc:
        logger.warning("torch_thread_setup_failed", error=str(exc))


def configure_environment() -> None:
    """Configure ingestion dependencies safely and idempotently."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault(
        "ONNXRUNTIME_EXECUTION_PROVIDERS",
        "CUDAExecutionProvider,CPUExecutionProvider",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

    configure_tesseract()
    _configure_poppler()
    _configure_torch()
