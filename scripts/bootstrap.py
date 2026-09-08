"""Cross-platform, idempotent local environment bootstrap for Python 3.12."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def venv_python(venv: Path) -> Path:
    suffix = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    return venv / suffix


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
            "all additionally downloads DeepDoc."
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

    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        shutil.copy2(PROJECT_ROOT / ".env.sample", env_file)
        print("Created .env from .env.sample (existing files are never overwritten).")
    else:
        print("Keeping the existing .env unchanged.")

    for directory in ("uploads", "logs", "models"):
        (PROJECT_ROOT / directory).mkdir(parents=True, exist_ok=True)

    venv = args.venv.resolve()
    python = venv_python(venv)
    if not args.skip_dependencies:
        if not python.exists():
            run([sys.executable, "-m", "venv", str(venv)])
        run([str(python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        run([str(python), "-m", "pip", "install", "poetry>=2,<3"])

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
