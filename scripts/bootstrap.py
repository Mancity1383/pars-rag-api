"""Cross-platform, idempotent local environment bootstrap for Python 3.12."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_MARKER = ".pars-rag-main-venv"
BOOTSTRAP_PACKAGES = (
    "pip==25.2",
    "setuptools==80.9.0",
    "wheel==0.45.1",
    "poetry==2.2.1",
)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def venv_python(venv: Path) -> Path:
    suffix = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    return venv / suffix


def validate_venv(venv: Path) -> None:
    """Refuse broad or unrelated targets before package installation."""
    forbidden = {Path(venv.anchor), Path.home().resolve(), PROJECT_ROOT}
    if venv in forbidden:
        raise SystemExit(f"Unsafe virtual-environment path refused: {venv}")
    python = venv_python(venv)
    marker = venv / VENV_MARKER
    default_venv = (PROJECT_ROOT / ".venv").resolve()
    if python.exists() and venv != default_venv and not marker.is_file():
        raise SystemExit(
            "Refusing to modify an existing unowned environment. Use the default "
            f"{default_venv} or an empty custom path."
        )


def check_free_space(*, profile: str, venv: Path, skip_dependencies: bool) -> None:
    if skip_dependencies:
        required = 1_000_000_000
    elif venv_python(venv).exists():
        required = 3_000_000_000
    else:
        required = 12_000_000_000 if profile == "standard" else 20_000_000_000
    free = shutil.disk_usage(PROJECT_ROOT).free
    if free < required:
        raise SystemExit(
            "Insufficient free disk space before setup: "
            f"need about {required / 1_000_000_000:.1f} GB, "
            f"have {free / 1_000_000_000:.1f} GB. Nothing was changed."
        )
    print(
        f"Disk preflight passed: {free / 1_000_000_000:.1f} GB free "
        f"({required / 1_000_000_000:.1f} GB setup budget)."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the Python 3.12 environment and download local models."
    )
    parser.add_argument(
        "--profile",
        choices=("standard", "full", "dev"),
        default="standard",
        help=(
            "standard=runtime, full=runtime+Docling, "
            "dev=full+test and evaluation tools"
        ),
    )
    parser.add_argument(
        "--models",
        choices=("none", "embedding", "required", "all"),
        default="required",
        help=(
            "required downloads embedding, reranker, and citation NLI; "
            "all additionally downloads DeepDoc and PP-DocLayout-S."
        ),
    )
    parser.add_argument("--venv", type=Path, default=PROJECT_ROOT / ".venv")
    parser.add_argument(
        "--skip-dependencies",
        action="store_true",
        help="Only prepare directories/config and optionally download models.",
    )
    parser.add_argument("--skip-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(
            f"Python 3.12 is required; current interpreter is {sys.version.split()[0]}"
        )

    venv = args.venv.resolve()
    validate_venv(venv)
    check_free_space(
        profile=args.profile,
        venv=venv,
        skip_dependencies=args.skip_dependencies,
    )

    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        shutil.copy2(PROJECT_ROOT / ".env.sample", env_file)
        print("Created .env from .env.sample (existing files are never overwritten).")
    else:
        print("Keeping the existing .env unchanged.")

    for directory in ("uploads", "logs", "models"):
        (PROJECT_ROOT / directory).mkdir(parents=True, exist_ok=True)

    python = venv_python(venv)
    if not args.skip_dependencies:
        if not python.exists():
            run([sys.executable, "-m", "venv", str(venv)])
        (venv / VENV_MARKER).write_text(
            "Managed by Pars RAG scripts/bootstrap.py\n", encoding="utf-8"
        )
        run([str(python), "-m", "pip", "install", "--upgrade", *BOOTSTRAP_PACKAGES])

        poetry = venv / ("Scripts/poetry.exe" if os.name == "nt" else "bin/poetry")
        child_env = os.environ.copy()
        child_env["VIRTUAL_ENV"] = str(venv)
        child_env["POETRY_VIRTUALENVS_CREATE"] = "false"
        child_env["PATH"] = str(python.parent) + os.pathsep + child_env.get("PATH", "")
        command = [str(poetry), "install", "--no-root", "--no-interaction"]
        if args.profile in {"full", "dev"}:
            command.extend(["--extras", "docling"])
        if args.profile == "dev":
            command.extend(["--with", "dev,evaluation"])
        else:
            command.extend(["--without", "dev,evaluation"])
        run(command, env=child_env)
        run([str(python), "-m", "pip", "check"])
    elif not python.exists():
        raise SystemExit("--skip-dependencies requires an existing .venv")

    if args.models != "none":
        if args.models == "embedding":
            targets = ["embedding"]
        elif args.models == "required":
            targets = ["embedding", "reranker", "nli"]
        else:
            targets = ["all"]
        run([str(python), "scripts/download_models.py", *targets])

    if not args.skip_check:
        run([str(python), "scripts/check_setup.py"])

    print("Bootstrap complete. Edit .env, initialize Oracle, then start the API.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
