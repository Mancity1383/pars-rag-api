"""Chunking Strategy Grid Search.

Compares different chunking configurations against a labeled evaluation
dataset, measuring Recall@K, MRR, and nDCG@10 for each combination.

Usage:
    python -m evaluation.scripts.chunking_grid_search \
        --dataset evaluation/datasets/chunking_eval_dataset.json \
        --output evaluation/results/chunking_grid_results.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.metrics import source_ranking_metrics
from src.config.logging import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────────
# Default search grid
# ──────────────────────────────────────────────────────────────
DEFAULT_GRID: dict[str, list[Any]] = {
    # 480 leaves room inside a 512-token encoder for special tokens, model
    # prefixes, and bounded retrieval enrichment.
    "max_tokens": [256, 384, 480],
    "overlap_tokens": [0, 32, 48, 64],
}


def _grid_combinations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Generate all parameter combinations from a grid."""
    keys = list(grid.keys())
    values = list(grid.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def validate_grid(
    grid: dict[str, list[Any]],
    *,
    embedding_max_sequence_tokens: int = 512,
    reserved_tokens: int = 16,
) -> None:
    """Reject chunk sizes that would be silently truncated by the encoder."""

    usable = max(1, int(embedding_max_sequence_tokens) - max(0, int(reserved_tokens)))
    max_values = grid.get("max_tokens") or []
    overlap_values = grid.get("overlap_tokens") or []
    if not max_values or not overlap_values:
        raise ValueError("Grid must contain non-empty max_tokens and overlap_tokens lists")
    invalid_max = [value for value in max_values if int(value) <= 0 or int(value) > usable]
    if invalid_max:
        raise ValueError(
            "Chunk grid exceeds the usable embedding window "
            f"({usable} tokens after reserve): {invalid_max}"
        )
    invalid_overlap = [value for value in overlap_values if int(value) < 0]
    if invalid_overlap:
        raise ValueError(f"Chunk overlap cannot be negative: {invalid_overlap}")
    invalid_pairs = [
        (int(max_tokens), int(overlap))
        for max_tokens in max_values
        for overlap in overlap_values
        if int(overlap) > int(max_tokens) // 2
    ]
    if invalid_pairs:
        raise ValueError(
            "Chunk overlap cannot exceed half the chunk size: "
            f"{invalid_pairs[:5]}"
        )


RetrievalRunner = Callable[[dict[str, Any], dict[str, Any]], Sequence[str]]


def _config_key(params: dict[str, Any]) -> str:
    """Return the canonical dataset key for a materialized retrieval run."""
    return json.dumps(params, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _retrieved_for_config(
    record: dict[str, Any],
    params: dict[str, Any],
    retrieval_runner: RetrievalRunner | None,
) -> list[str]:
    if retrieval_runner is not None:
        return [str(value) for value in retrieval_runner(record, params)]

    by_config = record.get("retrieved_chunk_ids_by_config")
    if not isinstance(by_config, dict):
        raise ValueError(
            "Chunking evaluation requires a retrieval_runner that really re-chunks "
            "and retrieves, or retrieved_chunk_ids_by_config materialized for every "
            "configuration. A single static retrieved_chunk_ids list is rejected "
            "because it makes all grid points identical."
        )
    key = _config_key(params)
    if key not in by_config:
        raise ValueError(
            f"Missing materialized retrieval results for chunking config {key}"
        )
    values = by_config[key]
    if not isinstance(values, list):
        raise TypeError(f"Retrieval results for {key} must be a list of chunk IDs")
    return [str(value) for value in values]


def evaluate_chunking_config(
    eval_records: list[dict],
    params: dict[str, Any],
    *,
    retrieval_runner: RetrievalRunner | None = None,
) -> dict[str, float]:
    """Evaluate one config using actual or explicitly materialized retrieval."""
    all_recall_5 = []
    all_recall_10 = []
    all_mrr = []
    all_ndcg_10 = []

    for record in eval_records:
        expected = record.get("expected_chunk_ids", [])
        if not expected:
            continue
        retrieved = _retrieved_for_config(record, params, retrieval_runner)

        metrics_5 = source_ranking_metrics(
            expected_sources=expected,
            retrieved_sources=retrieved,
            k=5,
        )
        metrics_10 = source_ranking_metrics(
            expected_sources=expected,
            retrieved_sources=retrieved,
            k=10,
        )
        all_recall_5.append(metrics_5.get("recall_at_k") or 0.0)
        all_recall_10.append(metrics_10.get("recall_at_k") or 0.0)
        all_mrr.append(metrics_10.get("mrr") or 0.0)
        all_ndcg_10.append(metrics_10.get("ndcg_at_k") or 0.0)

    n = max(len(all_recall_5), 1)
    return {
        "recall_at_5": round(sum(all_recall_5) / n, 4),
        "recall_at_10": round(sum(all_recall_10) / n, 4),
        "mrr": round(sum(all_mrr) / n, 4),
        "ndcg_at_10": round(sum(all_ndcg_10) / n, 4),
        "sample_count": len(all_recall_5),
    }


def run_grid_search(
    eval_records: list[dict],
    grid: dict[str, list[Any]] | None = None,
    *,
    retrieval_runner: RetrievalRunner | None = None,
    embedding_max_sequence_tokens: int = 512,
    reserved_tokens: int = 16,
) -> list[dict[str, Any]]:
    """Test each chunking config and report retrieval metrics."""
    grid = grid or DEFAULT_GRID
    validate_grid(
        grid,
        embedding_max_sequence_tokens=embedding_max_sequence_tokens,
        reserved_tokens=reserved_tokens,
    )
    combos = _grid_combinations(grid)
    results = []

    logger.info(
        "grid_search_started",
        total_configs=len(combos),
        grid_params=list(grid.keys()),
    )

    for i, params in enumerate(combos, 1):
        start = time.time()
        metrics = evaluate_chunking_config(
            eval_records,
            params,
            retrieval_runner=retrieval_runner,
        )
        elapsed = round(time.time() - start, 2)

        result = {
            **params,
            **metrics,
            "elapsed_seconds": elapsed,
        }
        results.append(result)

        logger.info(
            "grid_config_evaluated",
            config_num=f"{i}/{len(combos)}",
            params=params,
            recall_at_5=metrics["recall_at_5"],
            mrr=metrics["mrr"],
        )

    # Sort by recall@5 descending, then MRR
    results.sort(
        key=lambda r: (r["recall_at_5"], r["mrr"]),
        reverse=True,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="Chunking grid search")
    parser.add_argument(
        "--dataset",
        type=str,
        default="evaluation/datasets/chunking_eval_dataset.json",
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--embedding-max-sequence-tokens",
        type=int,
        default=512,
        help="Encoder window used to reject truncating chunk configurations.",
    )
    parser.add_argument(
        "--reserved-tokens",
        type=int,
        default=16,
        help="Window reserved for special tokens, prefixes, and enrichment.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation/results/chunking_grid_results.json",
        help="Path to output results JSON",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        print("Create an evaluation dataset first. See template at:")
        print("  evaluation/datasets/chunking_eval_template.json")
        sys.exit(1)

    with open(dataset_path, encoding="utf-8") as f:
        eval_records = json.load(f)

    print(f"Loaded {len(eval_records)} evaluation records")
    results = run_grid_search(
        eval_records,
        embedding_max_sequence_tokens=args.embedding_max_sequence_tokens,
        reserved_tokens=args.reserved_tokens,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nGrid search complete. {len(results)} configs evaluated.")
    print(f"Results saved to: {output_path}")
    if results:
        best = results[0]
        print(
            f"\nBest config: max_tokens={best['max_tokens']}, overlap={best['overlap_tokens']}"
        )
        print(
            f"  Recall@5={best['recall_at_5']}, MRR={best['mrr']}, nDCG@10={best['ndcg_at_10']}"
        )


if __name__ == "__main__":
    main()
