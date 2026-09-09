"""Download the local model artifacts used by the RAG runtime.

This script intentionally keeps model binaries outside Git.  It is safe to run
more than once; Hugging Face resumes partial downloads and reuses its cache.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_REPO = "PartAI/Tooka-SBERT-V2-Large"
RERANKER_REPO = "BAAI/bge-reranker-v2-m3"
DEEPDOC_REPO = "InfiniFlow/deepdoc"
NLI_REPO = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
PADDLE_LAYOUT_REPO = "PaddlePaddle/PP-DocLayout-S"

# Immutable Hugging Face commits. This makes a fresh setup reproducible and
# prevents a model owner updating `main` underneath an installation.
REVISIONS = {
    EMBEDDING_REPO: "b59682efa961122cc0e4408296d5852870c82eae",
    RERANKER_REPO: "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    NLI_REPO: "0a71e92a985b6e1ad1828cf67ce9c459639c1dca",
    DEEPDOC_REPO: "9c7aa2c730d7a242d7f04cf6109a6a239aefc717",
    PADDLE_LAYOUT_REPO: "8ac289e66575bb9bba6e15c53719d8b15cc9b3b2",
}

# Conservative on-disk budgets, including metadata/tokenizers and download
# headroom. Existing complete targets do not count toward the preflight total.
DOWNLOAD_BUDGETS = {
    "embedding": 1_700_000_000,
    "reranker": 2_600_000_000,
    "nli": 600_000_000,
    "deepdoc": 120_000_000,
    "paddle-layout": 80_000_000,
}
TRANSFORMER_SAFE_FILES = [
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def _snapshot(repo_id: str, destination: Path, *, allow_patterns=None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - setup error path
        raise SystemExit(
            "huggingface-hub is missing. Run the bootstrap script first."
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {destination}")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=REVISIONS[repo_id],
                local_dir=str(destination),
                allow_patterns=allow_patterns,
                token=os.getenv("HF_TOKEN") or None,
                max_workers=2,
            )
            return
        except Exception as exc:
            last_error = exc
            if attempt == 3:
                break
            delay = 2**attempt
            print(
                f"Download interrupted ({type(exc).__name__}); "
                f"resuming in {delay}s [attempt {attempt + 1}/3]."
            )
            time.sleep(delay)
    raise RuntimeError(f"Could not download {repo_id} after 3 attempts") from last_error


def _require_file(path: Path, *, minimum_bytes: int, label: str) -> None:
    if not path.is_file() or path.stat().st_size < minimum_bytes:
        raise RuntimeError(
            f"{label} is incomplete: expected at least {minimum_bytes:,} bytes at {path}"
        )


def _require_json(path: Path, *, label: str) -> None:
    _require_file(path, minimum_bytes=2, label=label)
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} must contain a JSON object: {path}")


def download_embedding(destination: Path) -> None:
    _snapshot(EMBEDDING_REPO, destination)
    _require_file(
        destination / "model.safetensors",
        minimum_bytes=1_000_000_000,
        label="embedding model",
    )
    _require_json(destination / "config.json", label="embedding config")


def download_reranker(destination: Path) -> None:
    _snapshot(RERANKER_REPO, destination, allow_patterns=TRANSFORMER_SAFE_FILES)
    _require_file(
        destination / "model.safetensors",
        minimum_bytes=2_000_000_000,
        label="reranker model",
    )
    _require_json(destination / "config.json", label="reranker config")


def download_deepdoc(destination: Path) -> None:
    _snapshot(DEEPDOC_REPO, destination, allow_patterns=["layout.onnx"])
    _require_file(
        destination / "layout.onnx",
        minimum_bytes=50_000_000,
        label="DeepDoc layout model",
    )


def download_nli(destination: Path) -> None:
    _snapshot(NLI_REPO, destination, allow_patterns=TRANSFORMER_SAFE_FILES)
    _require_file(
        destination / "model.safetensors",
        minimum_bytes=350_000_000,
        label="citation NLI model",
    )
    _require_json(destination / "config.json", label="citation NLI config")


def download_paddle_layout(destination: Path) -> None:
    _snapshot(
        PADDLE_LAYOUT_REPO,
        destination,
        allow_patterns=[
            "config.json",
            "inference.json",
            "inference.pdiparams",
            "inference.yml",
        ],
    )
    _require_file(
        destination / "inference.pdiparams",
        minimum_bytes=4_000_000,
        label="PP-DocLayout-S weights",
    )
    _require_json(destination / "config.json", label="PP-DocLayout-S config")


def _target_paths(root: Path) -> dict[str, tuple[Path, int]]:
    return {
        "embedding": (root / "tooka_local_model" / "model.safetensors", 1_000_000_000),
        "reranker": (
            root / "models" / "reranker" / "bge-reranker-v2-m3" / "model.safetensors",
            2_000_000_000,
        ),
        "nli": (
            root
            / "models"
            / "citation-nli"
            / "multilingual-MiniLMv2-L6-mnli-xnli"
            / "model.safetensors",
            350_000_000,
        ),
        "deepdoc": (root / "models" / "deepdoc" / "layout.onnx", 50_000_000),
        "paddle-layout": (
            root
            / "models"
            / "paddlex"
            / "official_models"
            / "PP-DocLayout-S"
            / "inference.pdiparams",
            4_000_000,
        ),
    }


def _validate_project_root(root: Path) -> None:
    markers = (root / "pyproject.toml", root / ".env.sample", root / "scripts")
    if not all(path.exists() for path in markers):
        raise SystemExit(
            f"Refusing to download outside a Pars RAG project root: {root}"
        )


def _check_free_space(root: Path, targets: set[str]) -> None:
    target_paths = _target_paths(root)
    missing = {
        target
        for target in targets
        if not target_paths[target][0].is_file()
        or target_paths[target][0].stat().st_size < target_paths[target][1]
    }
    if not missing:
        return
    required = sum(DOWNLOAD_BUDGETS[target] for target in missing) + 1_000_000_000
    free = shutil.disk_usage(root).free
    if free < required:
        raise SystemExit(
            "Insufficient free disk space for model downloads: "
            f"need about {required / 1_000_000_000:.1f} GB, "
            f"have {free / 1_000_000_000:.1f} GB. Nothing was deleted."
        )
    print(
        f"Disk preflight passed: {free / 1_000_000_000:.1f} GB free; "
        f"about {required / 1_000_000_000:.1f} GB reserved for {', '.join(sorted(missing))}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Git-ignored model artifacts for Pars RAG."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        choices=("embedding", "reranker", "nli", "deepdoc", "paddle-layout", "all"),
        help="Models to download.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root (normally detected automatically).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    _validate_project_root(root)
    targets = set(args.targets)
    if "all" in targets:
        targets = {"embedding", "reranker", "nli", "deepdoc", "paddle-layout"}
    _check_free_space(root, targets)

    if "embedding" in targets:
        download_embedding(root / "tooka_local_model")
    if "reranker" in targets:
        download_reranker(root / "models" / "reranker" / "bge-reranker-v2-m3")
    if "nli" in targets:
        download_nli(
            root / "models" / "citation-nli" / "multilingual-MiniLMv2-L6-mnli-xnli"
        )
    if "deepdoc" in targets:
        download_deepdoc(root / "models" / "deepdoc")
    if "paddle-layout" in targets:
        download_paddle_layout(
            root / "models" / "paddlex" / "official_models" / "PP-DocLayout-S"
        )

    print("Requested model downloads are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
