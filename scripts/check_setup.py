"""Read-only readiness checks for a local Pars RAG installation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Check:
    level: str
    name: str
    message: str


def read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def is_placeholder(value: str) -> bool:
    lowered = value.casefold().strip()
    return not lowered or any(
        token in lowered
        for token in ("replace_with", "change_me", "your_api_key", "example")
    )


def tcp_reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def executable(name: str, extra: list[Path] | None = None) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in extra or []:
        if candidate.is_file():
            return str(candidate)
    return None


def configured_path(env: dict[str, str], key: str, default: str = "") -> Path | None:
    value = env.get(key, default).strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def isolated_import_check(
    python: Path,
    modules: tuple[str, ...],
    *,
    timeout_seconds: float = 45.0,
) -> tuple[bool, str]:
    """Verify an isolated Python runtime without importing it into this process."""

    statements = "; ".join(f"import {module}" for module in modules)
    try:
        completed = subprocess.run(
            [str(python), "-c", statements],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(5.0, timeout_seconds),
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if completed.returncode == 0:
        return True, ""
    detail = (completed.stderr or completed.stdout or "unknown import error").strip()
    return False, detail[-500:]


def collect_checks(*, services: bool) -> list[Check]:
    checks: list[Check] = []
    python_ok = sys.version_info[:2] == (3, 12)
    checks.append(
        Check(
            "ok" if python_ok else "error",
            "python",
            f"Python {sys.version.split()[0]} (required: 3.12.x)",
        )
    )

    env_path = PROJECT_ROOT / ".env"
    env = read_dotenv(env_path)
    checks.append(
        Check(
            "ok" if env else "error",
            "environment",
            ".env found" if env else "Missing .env; copy .env.sample first",
        )
    )

    preflight_backend = env.get("PDF_PREFLIGHT_BACKEND", "cascade").strip().lower()
    partition_strategies = {
        item.strip().lower()
        for item in env.get("PDF_PARTITION_STRATEGIES", "predictive").split(",")
        if item.strip()
    }
    if "predictive" in partition_strategies:
        required_paths: list[tuple[str, Path | None]] = []
        if preflight_backend in {
            "cascade",
            "glyphrush-cascade",
            "glyphrush",
            "glyph-rush",
        }:
            required_paths.append(
                (
                    "GlyphRush binary",
                    configured_path(env, "PDF_PREFLIGHT_GLYPHRUSH_BIN"),
                )
            )
        if preflight_backend in {"cascade", "glyphrush-cascade"}:
            required_paths.extend(
                [
                    (
                        "visual Python",
                        configured_path(env, "PDF_PREFLIGHT_VISUAL_PYTHON"),
                    ),
                    (
                        "visual worker",
                        configured_path(
                            env,
                            "PDF_PREFLIGHT_VISUAL_WORKER_SCRIPT",
                            "src/rag/ingestion/paddle_layout_worker.py",
                        ),
                    ),
                    (
                        "visual model",
                        configured_path(env, "PDF_PREFLIGHT_VISUAL_MODEL_DIR"),
                    ),
                ]
            )
        missing_preflight = [
            label for label, path in required_paths if path is None or not path.exists()
        ]
        if preflight_backend in {"cascade", "glyphrush-cascade"}:
            visual_python = configured_path(env, "PDF_PREFLIGHT_VISUAL_PYTHON")
            if visual_python is not None and visual_python.is_file():
                imports_ok, detail = isolated_import_check(
                    visual_python,
                    ("paddle", "paddleocr", "paddlex"),
                )
                if not imports_ok:
                    missing_preflight.append(
                        "visual Python imports paddle/paddleocr/paddlex "
                        f"({detail})"
                    )
        glyphrush = configured_path(env, "PDF_PREFLIGHT_GLYPHRUSH_BIN")
        if (
            preflight_backend
            in {"cascade", "glyphrush-cascade", "glyphrush", "glyph-rush"}
            and glyphrush is not None
            and os.name != "nt"
            and glyphrush.suffix.casefold() == ".exe"
        ):
            missing_preflight.append("Linux-compatible GlyphRush binary")
        backend_valid = preflight_backend in {
            "cascade",
            "glyphrush-cascade",
            "glyphrush",
            "glyph-rush",
            "pdf-inspector",
            "pdfinspector",
        }
        if not backend_valid:
            missing_preflight.append(f"supported backend ({preflight_backend})")
        checks.append(
            Check(
                "ok" if not missing_preflight else "error",
                "pdf-preflight",
                f"{preflight_backend} router dependencies ready"
                if not missing_preflight
                else "Missing: " + ", ".join(missing_preflight),
            )
        )

    required_modules = (
        "ahocorasick",
        "bm25s",
        "celery",
        "charset_normalizer",
        "dateparser",
        "docx",
        "easyocr",
        "fastapi",
        "fitz",
        "hazm",
        "httpx",
        "jdatetime",
        "langchain_core",
        "langchain_openai",
        "lark",
        "lxml",
        "multipart",
        "numpy",
        "onnxruntime",
        "openpyxl",
        "oracledb",
        "pandas",
        "pdf_inspector",
        "PIL",
        "pint",
        "pptx",
        "pydantic",
        "pymupdf4llm",
        "pypdf",
        "pytesseract",
        "rapidfuzz",
        "regex",
        "requests",
        "sentence_transformers",
        "sqlglot",
        "starlette",
        "structlog",
        "torch",
        "transformers",
        "truststore",
        "unstructured",
        "uvicorn",
        "xlrd",
        "z3",
    )
    missing = [name for name in required_modules if importlib.util.find_spec(name) is None]
    checks.append(
        Check(
            "ok" if not missing else "error",
            "dependencies",
            "Core Python dependencies found"
            if not missing
            else "Missing modules: " + ", ".join(missing),
        )
    )

    for check_name, env_key, default_path, download_target in (
        (
            "reranker-model",
            "RERANKER_MODEL",
            "models/reranker/bge-reranker-v2-m3",
            "reranker",
        ),
        (
            "citation-nli-model",
            "CITATION_NLI_MODEL",
            "models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli",
            "nli",
        ),
    ):
        configured = Path(env.get(env_key, default_path))
        if not configured.is_absolute():
            configured = PROJECT_ROOT / configured
        model_weights = configured / "model.safetensors"
        ready = (
            (configured / "config.json").is_file()
            and model_weights.is_file()
            and model_weights.stat().st_size > 1_000_000
        )
        checks.append(
            Check(
                "ok" if ready else "error",
                check_name,
                f"Model ready at {configured}"
                if ready
                else (
                    f"Required model missing; run scripts/download_models.py "
                    f"{download_target}"
                ),
            )
        )

    model_value = env.get("EMBEDDING_MODEL_PATH", "tooka_local_model")
    model_path = Path(model_value)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_file = model_path / "model.safetensors"
    model_ok = model_file.is_file() and model_file.stat().st_size > 1_000_000
    checks.append(
        Check(
            "ok" if model_ok else "error",
            "embedding-model",
            f"Embedding model ready at {model_path}"
            if model_ok
            else "Embedding model missing/incomplete; run scripts/download_models.py embedding",
        )
    )

    oracle_password = env.get("ORACLE_PASSWORD", "")
    oracle_configured = not is_placeholder(oracle_password)
    checks.append(
        Check(
            "ok" if oracle_configured else "error",
            "oracle-config",
            "Oracle credentials configured"
            if oracle_configured
            else "Set ORACLE_PASSWORD and the Oracle connection fields in .env",
        )
    )

    llm_key = env.get("BLUEMINDS_API_KEY", "")
    llm_configured = not is_placeholder(llm_key)
    checks.append(
        Check(
            "ok" if llm_configured else "error",
            "llm",
            "Chat provider key configured"
            if llm_configured
            else "Set BLUEMINDS_API_KEY before using generation/enrichment",
        )
    )

    upload_value = env.get("LOCAL_STORAGE_DIR", "uploads")
    upload_path = Path(upload_value)
    if not upload_path.is_absolute():
        upload_path = PROJECT_ROOT / upload_path
    storage_ok = upload_path.is_dir() and os.access(upload_path, os.W_OK)
    checks.append(
        Check(
            "ok" if storage_ok else "error",
            "storage",
            f"Writable upload directory: {upload_path}"
            if storage_ok
            else f"Upload directory is missing or not writable: {upload_path}",
        )
    )

    tesseract_candidates = [
        Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        / "Tesseract-OCR/tesseract.exe"
    ]
    configured_tesseract = env.get("TESSERACT_CMD", "").strip()
    if configured_tesseract:
        tesseract_candidates.insert(0, Path(configured_tesseract))
    tesseract = executable("tesseract", tesseract_candidates)
    checks.append(
        Check(
            "ok" if tesseract else "warning",
            "tesseract",
            f"Found: {tesseract}" if tesseract else "Optional OCR executable not found",
        )
    )
    if tesseract:
        try:
            completed = subprocess.run(
                [tesseract, "--list-langs"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                shell=False,
            )
            languages = {
                line.strip().casefold()
                for line in (completed.stdout or "").splitlines()
                if line.strip()
            }
            missing_languages = sorted({"fas", "eng"} - languages)
            checks.append(
                Check(
                    "ok" if completed.returncode == 0 and not missing_languages else "warning",
                    "tesseract-langs",
                    "Persian and English language packs found"
                    if completed.returncode == 0 and not missing_languages
                    else "Missing OCR language packs: " + ", ".join(missing_languages),
                )
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks.append(
                Check("warning", "tesseract-langs", f"Could not inspect languages: {exc}")
            )
    poppler = executable("pdftoppm")
    checks.append(
        Check(
            "ok" if poppler else "warning",
            "poppler",
            f"Found: {poppler}" if poppler else "Optional Poppler executable not found",
        )
    )
    docling = importlib.util.find_spec("docling") is not None
    checks.append(
        Check(
            "ok" if docling else "warning",
            "docling",
            "Optional Docling fallback installed"
            if docling
            else "Optional Docling fallback is not installed (use --profile full)",
        )
    )

    if services and env:
        oracle_host = env.get("ORACLE_HOST", "localhost")
        oracle_port = int(env.get("ORACLE_PORT", "1521"))
        oracle_up = tcp_reachable(oracle_host, oracle_port)
        checks.append(
            Check(
                "ok" if oracle_up else "error",
                "oracle-service",
                f"Oracle TCP endpoint reachable at {oracle_host}:{oracle_port}"
                if oracle_up
                else f"Oracle is not reachable at {oracle_host}:{oracle_port}",
            )
        )
        execution_mode = env.get("INGESTION_EXECUTION_MODE", "inline").strip().lower()
        if execution_mode == "inline":
            checks.append(
                Check(
                    "ok",
                    "ingestion-execution",
                    "Inline background ingestion selected; Redis is not required",
                )
            )
        else:
            redis_url = env.get("REDIS_URL", "redis://localhost:6379/0")
            redis_host = "localhost"
            redis_port = 6379
            try:
                from urllib.parse import urlparse

                parsed = urlparse(redis_url)
                redis_host = parsed.hostname or redis_host
                redis_port = parsed.port or redis_port
            except ValueError:
                pass
            redis_up = tcp_reachable(redis_host, redis_port)
            checks.append(
                Check(
                    "ok" if redis_up else "warning",
                    "redis-service",
                    f"Redis reachable at {redis_host}:{redis_port}"
                    if redis_up
                    else "Redis is unavailable; auto mode will use inline ingestion",
                )
            )
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate local project readiness.")
    parser.add_argument(
        "--services",
        action="store_true",
        help="Probe Oracle and, only for celery/auto mode, Redis TCP ports",
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when required checks fail")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checks = collect_checks(services=args.services)
    if args.json:
        print(json.dumps([asdict(check) for check in checks], ensure_ascii=False, indent=2))
    else:
        icons = {"ok": "[OK]", "warning": "[WARN]", "error": "[ERROR]"}
        for check in checks:
            print(f"{icons[check.level]:7} {check.name:18} {check.message}")
        errors = sum(check.level == "error" for check in checks)
        warnings = sum(check.level == "warning" for check in checks)
        print(f"\nSummary: {errors} error(s), {warnings} warning(s)")
    return 1 if args.strict and any(check.level == "error" for check in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
