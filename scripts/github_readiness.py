"""Audit tracked files before publishing this repository to GitHub."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PREFIXES = (
    ".benchmarks/",
    "logs/",
    "models/",
    "tooka_local_model/",
    "uploads/",
    "data/pars_ingest/raw/",
    "evaluation/annotation/",
)
FORBIDDEN_NAMES = {".env", ".env.local"}
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={PROJECT_ROOT.as_posix()}", *args],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout


def tracked_files() -> list[str]:
    output = git("ls-files", "-z")
    return [path for path in output.split("\0") if path]


def audit(*, include_history: bool) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    files = tracked_files()
    ignored_tracked = [
        path
        for path in git("ls-files", "-ci", "--exclude-standard", "-z").split("\0")
        if path
    ]
    errors.extend(
        f"Git-ignored artifact is still tracked: {path}"
        for path in ignored_tracked
    )
    for relative in files:
        normalized = relative.replace("\\", "/")
        name = Path(normalized).name
        if name in FORBIDDEN_NAMES or any(
            normalized.startswith(prefix) for prefix in FORBIDDEN_PREFIXES
        ):
            errors.append(f"local/private artifact is tracked: {normalized}")

        path = PROJECT_ROOT / relative
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > 90 * 1024 * 1024:
            errors.append(f"working file exceeds 90 MiB: {normalized} ({size / 1024**2:.1f} MiB)")
        if size > 2 * 1024 * 1024:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            errors.append(f"possible credential in tracked file: {normalized}")

    for required in ("README.md", ".env.sample", "pyproject.toml"):
        if required not in files and not (PROJECT_ROOT / required).is_file():
            errors.append(f"required repository file is missing: {required}")

    if not (PROJECT_ROOT / "poetry.lock").is_file():
        warnings.append("poetry.lock is missing; run setup once and commit the generated lock file")

    if include_history:
        try:
            lfs_files = git("lfs", "ls-files").strip()
        except subprocess.CalledProcessError:
            lfs_files = ""
        if lfs_files:
            warnings.append(
                "Git LFS objects exist in reachable history; a fresh GitHub push may upload them"
            )
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Check repository publication readiness.")
    parser.add_argument("--history", action="store_true", help="Also inspect reachable Git LFS history")
    args = parser.parse_args()
    try:
        errors, warnings = audit(include_history=args.history)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Git audit could not run: {exc}")
        return 2

    for message in errors:
        print(f"[ERROR] {message}")
    for message in warnings:
        print(f"[WARN]  {message}")
    if not errors:
        print("[OK]    No blocking tracked-file or secret issue was found.")
    print(f"Summary: {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
