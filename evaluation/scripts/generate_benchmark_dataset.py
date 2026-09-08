"""Validate, canonicalize, and create deterministic dev/test benchmark splits."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.dataset import load_dataset, save_dataset  # noqa: E402


def _split_for(record_id: str, seed: str, test_ratio: float) -> str:
    digest = hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / (2**64 - 1)
    return "test" if fraction < test_ratio else "dev"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--seed", default="six-figure-rag-v1")
    parser.add_argument("--allow-missing-reference", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.05 <= args.test_ratio <= 0.95:
        raise ValueError("--test-ratio must be between 0.05 and 0.95")
    records = load_dataset(
        args.input,
        require_reference=not args.allow_missing_reference,
    )
    for record in records:
        if not record["split"]:
            record["split"] = _split_for(
                record["noise_group"] or record["id"],
                args.seed,
                args.test_ratio,
            )
    group_splits: dict[str, set[str]] = {}
    for record in records:
        if record["noise_group"]:
            group_splits.setdefault(record["noise_group"], set()).add(record["split"])
    split_groups = {
        group: splits for group, splits in group_splits.items() if len(splits) != 1
    }
    if split_groups:
        raise ValueError(
            "clean/noisy variants must remain in the same split: " f"{split_groups}"
        )
    save_dataset(records, args.output)
    dev_count = sum(record["split"] == "dev" for record in records)
    test_count = sum(record["split"] == "test" for record in records)
    print(f"Saved {len(records)} records: dev={dev_count}, test={test_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
