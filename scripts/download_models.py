"""Download the local model artifacts used by the RAG runtime.

This script intentionally keeps model binaries outside Git.  It is safe to run
more than once; Hugging Face resumes partial downloads and reuses its cache.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_REPO = "PartAI/Tooka-SBERT-V2-Large"
RERANKER_REPO = "BAAI/bge-reranker-v2-m3"
DEEPDOC_REPO = "InfiniFlow/deepdoc"
NLI_REPO = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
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


def download_embedding(destination: Path) -> None:
    _snapshot(EMBEDDING_REPO, destination)
    model_file = destination / "model.safetensors"
    if not model_file.is_file() or model_file.stat().st_size < 1_000_000:
        raise RuntimeError("The embedding model download is incomplete")


def download_reranker(destination: Path) -> None:
    _snapshot(RERANKER_REPO, destination, allow_patterns=TRANSFORMER_SAFE_FILES)
    model_file = destination / "model.safetensors"
    if not model_file.is_file() or model_file.stat().st_size < 1_000_000:
        raise RuntimeError("The reranker download is incomplete")


def download_deepdoc(destination: Path) -> None:
    _snapshot(DEEPDOC_REPO, destination, allow_patterns=["layout.onnx"])
    if not (destination / "layout.onnx").is_file():
        raise RuntimeError("The DeepDoc layout model download is incomplete")


def download_nli(destination: Path) -> None:
    _snapshot(NLI_REPO, destination, allow_patterns=TRANSFORMER_SAFE_FILES)
    model_file = destination / "model.safetensors"
    if not model_file.is_file() or model_file.stat().st_size < 1_000_000:
        raise RuntimeError("The citation NLI model download is incomplete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Git-ignored model artifacts for Pars RAG."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        choices=("embedding", "reranker", "nli", "deepdoc", "all"),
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
    targets = set(args.targets)
    if "all" in targets:
        targets = {"embedding", "reranker", "nli", "deepdoc"}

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

    print("Requested model downloads are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
