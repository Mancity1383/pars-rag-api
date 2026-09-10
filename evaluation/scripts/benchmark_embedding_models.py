"""Reproducible Persian retrieval benchmark for local embedding models.

The benchmark uses standard information-retrieval measures on an MTEB-style
dataset and keeps model-specific query/document formatting explicit.  It is
designed for comparing a deployed model with a candidate replacement without
silently changing preprocessing, prompts, corpus scope, or relevance labels.

Example (full FaMTEB corpus)::

    py -3.12 -m evaluation.scripts.benchmark_embedding_models \
      --model deployed=tooka_local_model --profile deployed=plain \
      --model tooka-v2=tooka_local_model --profile tooka-v2=tooka-v2 \
      --model matina=models/matina_sentence_embedding --profile matina=symmetric

The Matina repository is gated.  Download it from the official source after
accepting its non-commercial terms; a README-only partial download is rejected.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.persian_normalizer import normalize_persian_text  # noqa: E402

DEFAULT_DATASET = ROOT / "evaluation" / "datasets" / "famteb_persian_web"
DEFAULT_OUTPUT = ROOT / "evaluation" / "results" / "embedding_benchmark.json"
DEFAULT_CACHE = ROOT / ".benchmarks" / "embedding_cache"
DEFAULT_MODELS = (
    "deployed=tooka_local_model",
    "tooka-v2=tooka_local_model",
    "matina=models/matina_sentence_embedding",
)
DEFAULT_PROFILES = (
    "deployed=plain",
    "tooka-v2=tooka-v2",
    "matina=symmetric",
)
PROFILE_PREFIXES = {
    "plain": ("", ""),
    "symmetric": ("", ""),
    "tooka-v2": ("سوال: ", "متن: "),
}
METRIC_NAMES = (
    "nDCG@10",
    "MAP@100",
    "MRR@10",
    "Recall@1",
    "Recall@3",
    "Recall@5",
    "Recall@10",
    "Recall@100",
    "Success@1",
    "Success@5",
    "Success@10",
)


@dataclass(frozen=True)
class ModelSpec:
    label: str
    reference: str
    profile: str
    query_prefix: str
    document_prefix: str


@dataclass(frozen=True)
class RetrievalDataset:
    corpus_ids: list[str]
    corpus_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, float]]
    excluded_queries_without_positive_qrels: int
    sampled: bool


def _parse_assignments(values: Sequence[str], *, option: str) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for value in values:
        label, separator, item = value.partition("=")
        label = label.strip()
        item = item.strip()
        if not separator or not label or not item:
            raise ValueError(f"{option} must use LABEL=VALUE; received {value!r}")
        if label in assignments:
            raise ValueError(f"Duplicate label {label!r} in {option}")
        assignments[label] = item
    return assignments


def build_model_specs(
    model_values: Sequence[str], profile_values: Sequence[str]
) -> list[ModelSpec]:
    models = _parse_assignments(model_values, option="--model")
    profiles = _parse_assignments(profile_values, option="--profile")
    unknown = set(profiles) - set(models)
    if unknown:
        raise ValueError(
            f"Profiles supplied for unknown model labels: {sorted(unknown)}"
        )
    specs: list[ModelSpec] = []
    for label, reference in models.items():
        profile = profiles.get(label, "symmetric")
        if profile not in PROFILE_PREFIXES:
            raise ValueError(
                f"Unknown profile {profile!r} for {label!r}; choose from "
                f"{sorted(PROFILE_PREFIXES)}"
            )
        query_prefix, document_prefix = PROFILE_PREFIXES[profile]
        specs.append(
            ModelSpec(
                label=label,
                reference=reference,
                profile=profile,
                query_prefix=query_prefix,
                document_prefix=document_prefix,
            )
        )
    return specs


def _parquet_file(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"))
    if len(files) != 1:
        raise ValueError(
            f"Expected exactly one parquet file in {folder}; found {len(files)}"
        )
    return files[0]


def _stable_sample(values: Iterable[str], limit: int | None, seed: int) -> list[str]:
    ordered = list(values)
    if limit is None or limit >= len(ordered):
        return ordered
    if limit <= 0:
        raise ValueError("Sample limits must be positive")
    return sorted(
        ordered,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).digest(),
    )[:limit]


def load_mteb_dataset(
    dataset_dir: Path,
    *,
    max_queries: int | None = None,
    smoke_max_documents: int | None = None,
    seed: int = 20260824,
) -> RetrievalDataset:
    """Load an MTEB parquet dataset and keep only strictly positive qrels.

    A smoke corpus always contains every positive document for selected queries,
    then adds deterministic distractors.  Its scores are diagnostic only and are
    explicitly marked as sampled in the output.
    """

    dataset_dir = dataset_dir.resolve()
    corpus_frame = pd.read_parquet(_parquet_file(dataset_dir / "corpus"))
    query_frame = pd.read_parquet(_parquet_file(dataset_dir / "queries"))
    qrels_frame = pd.read_parquet(_parquet_file(dataset_dir / "qrels"))
    required = {
        "corpus": ({"_id", "text", "title"}, set(corpus_frame.columns)),
        "queries": ({"_id", "text"}, set(query_frame.columns)),
        "qrels": ({"query-id", "corpus-id", "score"}, set(qrels_frame.columns)),
    }
    for name, (expected, actual) in required.items():
        missing = expected - actual
        if missing:
            raise ValueError(f"{name} parquet is missing columns: {sorted(missing)}")

    corpus_frame = corpus_frame.copy()
    query_frame = query_frame.copy()
    qrels_frame = qrels_frame.copy()
    corpus_frame["_id"] = corpus_frame["_id"].astype(str)
    query_frame["_id"] = query_frame["_id"].astype(str)
    qrels_frame["query-id"] = qrels_frame["query-id"].astype(str)
    qrels_frame["corpus-id"] = qrels_frame["corpus-id"].astype(str)
    qrels_frame["score"] = pd.to_numeric(qrels_frame["score"], errors="raise")
    positive = qrels_frame[qrels_frame["score"] > 0]

    positive_query_ids = set(positive["query-id"])
    available_query_ids = set(query_frame["_id"])
    eligible_query_ids = [
        query_id for query_id in query_frame["_id"] if query_id in positive_query_ids
    ]
    selected_query_ids = _stable_sample(eligible_query_ids, max_queries, seed)
    selected_query_set = set(selected_query_ids)
    selected_positive = positive[positive["query-id"].isin(selected_query_set)]

    qrels: dict[str, dict[str, float]] = {}
    for row in selected_positive.itertuples(index=False, name=None):
        query_id, corpus_id, score = str(row[0]), str(row[1]), float(row[2])
        qrels.setdefault(query_id, {})[corpus_id] = max(
            score, qrels.get(query_id, {}).get(corpus_id, float("-inf"))
        )

    corpus_ids = corpus_frame["_id"].tolist()
    corpus_id_set = set(corpus_ids)
    missing_documents = {
        corpus_id for relevance in qrels.values() for corpus_id in relevance
    } - corpus_id_set
    if missing_documents:
        preview = sorted(missing_documents)[:5]
        raise ValueError(
            f"Positive qrels reference missing corpus documents: {preview}"
        )

    sampled = smoke_max_documents is not None
    if smoke_max_documents is not None:
        required_documents = {
            corpus_id for relevance in qrels.values() for corpus_id in relevance
        }
        if smoke_max_documents < len(required_documents):
            raise ValueError(
                "--smoke-max-documents is smaller than the positive-document set "
                f"({smoke_max_documents} < {len(required_documents)})"
            )
        distractors = [item for item in corpus_ids if item not in required_documents]
        sampled_distractors = _stable_sample(
            distractors,
            smoke_max_documents - len(required_documents),
            seed + 1,
        )
        selected_corpus_ids = required_documents | set(sampled_distractors)
        corpus_frame = corpus_frame[corpus_frame["_id"].isin(selected_corpus_ids)]

    query_lookup = dict(zip(query_frame["_id"], query_frame["text"], strict=True))
    query_ids = [query_id for query_id in selected_query_ids if query_id in qrels]
    corpus_texts = [
        "\n".join(
            part.strip()
            for part in (str(row.title or ""), str(row.text or ""))
            if part.strip() and part.strip().casefold() != "nan"
        )
        for row in corpus_frame.itertuples(index=False)
    ]
    excluded = len(available_query_ids - positive_query_ids)
    if not query_ids:
        raise ValueError("No queries with positive qrels are available")
    return RetrievalDataset(
        corpus_ids=corpus_frame["_id"].tolist(),
        corpus_texts=corpus_texts,
        query_ids=query_ids,
        query_texts=[str(query_lookup[query_id] or "") for query_id in query_ids],
        qrels=qrels,
        excluded_queries_without_positive_qrels=excluded,
        sampled=sampled,
    )


def _prepare_texts(texts: Sequence[str], prefix: str, normalization: str) -> list[str]:
    if normalization == "project":
        values = [normalize_persian_text(str(text or "")) for text in texts]
    elif normalization == "raw":
        values = [str(text or "") for text in texts]
    else:
        raise ValueError("normalization must be 'project' or 'raw'")
    return [f"{prefix}{value}" for value in values]


def validate_local_model(reference: str) -> tuple[bool, str | None]:
    """Reject incomplete local SentenceTransformer downloads before model loading."""

    path = Path(reference)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return False, f"model path does not exist: {path}"
    required = (path / "modules.json", path / "config.json")
    missing = [item.name for item in required if not item.exists()]
    weights = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    if missing or not weights:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if not weights:
            details.append("missing model weights")
        return False, f"incomplete local model at {path}: {'; '.join(details)}"
    return True, None


def _manifest_fingerprint(paths: Sequence[Path], extra: dict[str, Any]) -> str:
    manifest = []
    for path in sorted(paths, key=lambda item: str(item).casefold()):
        stat = path.stat()
        manifest.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(
        {"files": manifest, "extra": extra},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _sequence_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _model_files(reference: str) -> list[Path]:
    path = Path(reference)
    if not path.is_absolute():
        path = ROOT / path
    return [
        item
        for item in path.rglob("*")
        if item.is_file() and ".cache" not in item.parts
    ]


def _dataset_files(dataset_dir: Path) -> list[Path]:
    return sorted(dataset_dir.rglob("*.parquet"))


def _disk_size(paths: Sequence[Path]) -> int:
    return sum(path.stat().st_size for path in paths)


def _encode_with_backoff(
    model: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
    show_progress: bool,
) -> tuple[np.ndarray, int]:
    current_batch = max(1, batch_size)
    while True:
        try:
            result = model.encode(
                list(texts),
                batch_size=current_batch,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return np.asarray(result, dtype=np.float32), current_batch
        except Exception as exc:
            message = str(exc).casefold()
            if current_batch <= 1 or not (
                "out of memory" in message and ("cuda" in message or "gpu" in message)
            ):
                raise
            current_batch = max(1, current_batch // 2)
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass


def _encode_or_load(
    model: Any,
    texts: Sequence[str],
    *,
    cache_path: Path,
    batch_size: int,
    show_progress: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    if cache_path.exists():
        embeddings = np.load(cache_path, mmap_mode="r")
        if embeddings.shape[0] != len(texts):
            raise ValueError(
                f"Stale embedding cache {cache_path}: expected {len(texts)} rows, "
                f"found {embeddings.shape[0]}"
            )
        return embeddings, {"cache_hit": True, "seconds": 0.0, "items_per_second": None}

    started = time.perf_counter()
    embeddings, effective_batch = _encode_with_backoff(
        model,
        texts,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    elapsed = time.perf_counter() - started
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings, allow_pickle=False)
    return np.load(cache_path, mmap_mode="r"), {
        "cache_hit": False,
        "seconds": elapsed,
        "items_per_second": len(texts) / elapsed if elapsed else None,
        "effective_batch_size": effective_batch,
    }


def exact_cosine_top_k(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    *,
    k: int,
    query_batch_size: int = 32,
    corpus_block_size: int = 20_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact cosine top-k indices and scores using bounded RAM."""

    queries = np.asarray(query_embeddings, dtype=np.float32)
    if queries.ndim != 2 or corpus_embeddings.ndim != 2:
        raise ValueError("query and corpus embeddings must be rank-2 matrices")
    if queries.shape[1] != corpus_embeddings.shape[1]:
        raise ValueError("query and corpus embedding dimensions differ")
    if len(corpus_embeddings) == 0:
        raise ValueError("corpus embeddings are empty")
    k = min(max(1, k), len(corpus_embeddings))
    all_indices = np.empty((len(queries), k), dtype=np.int64)
    all_scores = np.empty((len(queries), k), dtype=np.float32)

    for query_start in range(0, len(queries), query_batch_size):
        query_block = queries[query_start : query_start + query_batch_size]
        best_scores = np.full((len(query_block), k), -np.inf, dtype=np.float32)
        best_indices = np.full((len(query_block), k), -1, dtype=np.int64)
        for corpus_start in range(0, len(corpus_embeddings), corpus_block_size):
            corpus_block = np.asarray(
                corpus_embeddings[corpus_start : corpus_start + corpus_block_size],
                dtype=np.float32,
            )
            scores = query_block @ corpus_block.T
            block_k = min(k, scores.shape[1])
            block_positions = np.argpartition(scores, -block_k, axis=1)[:, -block_k:]
            block_scores = np.take_along_axis(scores, block_positions, axis=1)
            block_indices = block_positions.astype(np.int64) + corpus_start
            candidate_scores = np.concatenate((best_scores, block_scores), axis=1)
            candidate_indices = np.concatenate((best_indices, block_indices), axis=1)
            chosen = np.argpartition(candidate_scores, -k, axis=1)[:, -k:]
            best_scores = np.take_along_axis(candidate_scores, chosen, axis=1)
            best_indices = np.take_along_axis(candidate_indices, chosen, axis=1)

        order = np.lexsort((best_indices, -best_scores), axis=1)
        best_scores = np.take_along_axis(best_scores, order, axis=1)
        best_indices = np.take_along_axis(best_indices, order, axis=1)
        query_stop = query_start + len(query_block)
        all_scores[query_start:query_stop] = best_scores
        all_indices[query_start:query_stop] = best_indices
    return all_indices, all_scores


def _average_precision_at_k(hits: Sequence[bool], relevant_count: int, k: int) -> float:
    if relevant_count <= 0:
        return 0.0
    found = 0
    precision_sum = 0.0
    for rank, hit in enumerate(hits[:k], start=1):
        if hit:
            found += 1
            precision_sum += found / rank
    return precision_sum / min(relevant_count, k)


def retrieval_metrics(
    *,
    query_ids: Sequence[str],
    ranked_corpus_ids: Sequence[Sequence[str]],
    qrels: dict[str, dict[str, float]],
) -> tuple[dict[str, float], dict[str, list[float]]]:
    if len(query_ids) != len(ranked_corpus_ids):
        raise ValueError("query IDs and ranked results have different lengths")
    values = {name: [] for name in METRIC_NAMES}
    for query_id, ranked in zip(query_ids, ranked_corpus_ids, strict=True):
        relevance = qrels.get(query_id, {})
        positive = {doc_id for doc_id, score in relevance.items() if score > 0}
        if not positive:
            continue
        hits = [str(doc_id) in positive for doc_id in ranked]
        for k in (1, 3, 5, 10, 100):
            found = sum(hits[:k])
            values[f"Recall@{k}"].append(found / len(positive))
        for k in (1, 5, 10):
            values[f"Success@{k}"].append(float(any(hits[:k])))
        reciprocal_rank = next(
            (1.0 / rank for rank, hit in enumerate(hits[:10], start=1) if hit),
            0.0,
        )
        values["MRR@10"].append(reciprocal_rank)
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, hit in enumerate(hits[:10], start=1)
            if hit
        )
        ideal = sum(
            1.0 / math.log2(rank + 1) for rank in range(1, min(len(positive), 10) + 1)
        )
        values["nDCG@10"].append(dcg / ideal if ideal else 0.0)
        values["MAP@100"].append(_average_precision_at_k(hits, len(positive), 100))
    if not values["nDCG@10"]:
        raise ValueError("No evaluated queries had positive qrels")
    aggregate = {
        name: float(statistics.fmean(metric_values))
        for name, metric_values in values.items()
    }
    return aggregate, values


def paired_significance(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    seed: int,
    bootstrap_samples: int = 2_000,
    permutation_samples: int = 10_000,
) -> dict[str, float]:
    left = np.asarray(candidate, dtype=np.float64)
    right = np.asarray(baseline, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1 or not len(left):
        raise ValueError("Paired metric vectors must be non-empty and have equal shape")
    differences = left - right
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(bootstrap_samples, dtype=np.float64)
    for start in range(0, bootstrap_samples, 256):
        stop = min(bootstrap_samples, start + 256)
        indices = rng.integers(
            0, len(differences), size=(stop - start, len(differences))
        )
        bootstrap_means[start:stop] = differences[indices].mean(axis=1)
    null_means = np.empty(permutation_samples, dtype=np.float64)
    for start in range(0, permutation_samples, 256):
        stop = min(permutation_samples, start + 256)
        signs = rng.choice((-1.0, 1.0), size=(stop - start, len(differences)))
        null_means[start:stop] = (signs * differences).mean(axis=1)
    extreme = int(np.count_nonzero(np.abs(null_means) >= abs(observed)))
    return {
        "mean_difference": observed,
        "bootstrap_ci_95_low": float(np.quantile(bootstrap_means, 0.025)),
        "bootstrap_ci_95_high": float(np.quantile(bootstrap_means, 0.975)),
        "paired_randomization_p_two_sided": (extreme + 1) / (permutation_samples + 1),
    }


def _percentile(values: Sequence[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def _measure_single_query_latency(
    model: Any,
    texts: Sequence[str],
    *,
    sample_count: int,
) -> dict[str, float | int] | None:
    if sample_count <= 0 or not texts:
        return None
    selected = list(texts[: min(sample_count, len(texts))])
    _encode_with_backoff(
        model, selected[: min(3, len(selected))], batch_size=1, show_progress=False
    )
    durations = []
    for text in selected:
        started = time.perf_counter()
        _encode_with_backoff(model, [text], batch_size=1, show_progress=False)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        durations.append((time.perf_counter() - started) * 1000.0)
    return {
        "sample_count": len(durations),
        "p50_ms": _percentile(durations, 0.50),
        "p95_ms": _percentile(durations, 0.95),
        "mean_ms": float(statistics.fmean(durations)),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _read_declared_license(reference: str) -> str | None:
    path = Path(reference)
    if not path.is_absolute():
        path = ROOT / path
    readme = path / "README.md"
    if not readme.exists():
        return None
    for line in readme.read_text(encoding="utf-8", errors="replace").splitlines()[:40]:
        if line.casefold().startswith("license:"):
            return line.split(":", 1)[1].strip() or None
    return None


def _evaluate_model(
    spec: ModelSpec,
    dataset: RetrievalDataset,
    *,
    dataset_dir: Path,
    normalization: str,
    device: str,
    batch_size: int,
    top_k: int,
    cache_dir: Path,
    latency_queries: int,
    show_progress: bool,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    from sentence_transformers import SentenceTransformer

    model_reference = Path(spec.reference)
    if not model_reference.is_absolute():
        model_reference = ROOT / model_reference
    model_files = _model_files(str(model_reference))
    fingerprint = _manifest_fingerprint(
        model_files + _dataset_files(dataset_dir),
        {
            "model_label": spec.label,
            "profile": spec.profile,
            "normalization": normalization,
            "corpus_count": len(dataset.corpus_ids),
            "query_count": len(dataset.query_ids),
            "corpus_ids_sha256": _sequence_digest(dataset.corpus_ids),
            "query_ids_sha256": _sequence_digest(dataset.query_ids),
        },
    )
    document_texts = _prepare_texts(
        dataset.corpus_texts, spec.document_prefix, normalization
    )
    query_texts = _prepare_texts(dataset.query_texts, spec.query_prefix, normalization)

    load_started = time.perf_counter()
    model = SentenceTransformer(
        str(model_reference),
        device=device,
        local_files_only=True,
    )
    load_seconds = time.perf_counter() - load_started
    dimension = int(model.get_sentence_embedding_dimension())
    max_sequence_length = int(model.max_seq_length)
    torch = None
    try:
        import torch

        if str(model.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(model.device)
    except Exception:
        pass

    corpus_embeddings, corpus_performance = _encode_or_load(
        model,
        document_texts,
        cache_path=cache_dir / f"{spec.label}-{fingerprint}-corpus.npy",
        batch_size=batch_size,
        show_progress=show_progress,
    )
    query_embeddings, query_performance = _encode_or_load(
        model,
        query_texts,
        cache_path=cache_dir / f"{spec.label}-{fingerprint}-queries.npy",
        batch_size=batch_size,
        show_progress=show_progress,
    )
    latency = _measure_single_query_latency(
        model,
        query_texts,
        sample_count=latency_queries,
    )
    ranking_started = time.perf_counter()
    top_indices, _scores = exact_cosine_top_k(
        query_embeddings,
        corpus_embeddings,
        k=top_k,
    )
    ranking_seconds = time.perf_counter() - ranking_started
    ranked_ids = [
        [dataset.corpus_ids[int(index)] for index in row] for row in top_indices
    ]
    aggregate, per_query = retrieval_metrics(
        query_ids=dataset.query_ids,
        ranked_corpus_ids=ranked_ids,
        qrels=dataset.qrels,
    )
    peak_gpu_bytes = None
    try:
        if torch is not None and str(model.device).startswith("cuda"):
            peak_gpu_bytes = int(torch.cuda.max_memory_allocated(model.device))
    except Exception:
        pass
    result = {
        "model": asdict(spec),
        "resolved_path": str(model_reference.resolve()),
        "declared_license": _read_declared_license(str(model_reference)),
        "fingerprint": fingerprint,
        "device": str(model.device),
        "dimension": dimension,
        "max_sequence_length": max_sequence_length,
        "model_disk_bytes": _disk_size(model_files),
        "load_seconds": load_seconds,
        "corpus_encoding": corpus_performance,
        "query_encoding": query_performance,
        "single_query_latency": latency,
        "ranking_seconds": ranking_seconds,
        "peak_gpu_allocated_bytes": peak_gpu_bytes,
        "metrics": aggregate,
    }
    del model, corpus_embeddings, query_embeddings, top_indices
    gc.collect()
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    return result, per_query


def _pairwise_comparisons(
    results: Sequence[dict[str, Any]],
    per_query: dict[str, dict[str, list[float]]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    comparisons = []
    for baseline_index, baseline in enumerate(results):
        for candidate in results[baseline_index + 1 :]:
            baseline_label = baseline["model"]["label"]
            candidate_label = candidate["model"]["label"]
            metrics = {}
            for metric_index, metric in enumerate(("nDCG@10", "MAP@100", "MRR@10")):
                metrics[metric] = paired_significance(
                    per_query[candidate_label][metric],
                    per_query[baseline_label][metric],
                    seed=seed + metric_index,
                )
            primary = metrics["nDCG@10"]
            statistically_significant = primary[
                "paired_randomization_p_two_sided"
            ] < 0.05 and not (
                primary["bootstrap_ci_95_low"] <= 0.0 <= primary["bootstrap_ci_95_high"]
            )
            if statistically_significant:
                winner = (
                    candidate_label
                    if primary["mean_difference"] > 0
                    else baseline_label
                )
            else:
                winner = "no_statistically_reliable_winner"
            comparisons.append(
                {
                    "baseline": baseline_label,
                    "candidate": candidate_label,
                    "candidate_minus_baseline": metrics,
                    "primary_metric": "nDCG@10",
                    "winner": winner,
                }
            )
    return comparisons


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _write_markdown(report: dict[str, Any], output_path: Path) -> Path:
    markdown_path = output_path.with_suffix(".md")
    lines = [
        "# Persian embedding retrieval benchmark",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        f"Dataset: `{report['dataset']['path']}`",
        "",
        (
            "**Diagnostic smoke run — do not cite these scores.**"
            if report["dataset"]["sampled"]
            else "**Full-corpus evaluation.**"
        ),
        "",
        "| Model | Profile | nDCG@10 | MAP@100 | MRR@10 | R@10 | R@100 | q p50 ms | License |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in report["results"]:
        metric = result["metrics"]
        latency = result.get("single_query_latency") or {}
        lines.append(
            "| {label} | {profile} | {ndcg} | {map_score} | {mrr} | {r10} | "
            "{r100} | {latency} | {license} |".format(
                label=result["model"]["label"],
                profile=result["model"]["profile"],
                ndcg=_format_number(metric["nDCG@10"]),
                map_score=_format_number(metric["MAP@100"]),
                mrr=_format_number(metric["MRR@10"]),
                r10=_format_number(metric["Recall@10"]),
                r100=_format_number(metric["Recall@100"]),
                latency=_format_number(latency.get("p50_ms"), 2),
                license=result.get("declared_license") or "not declared",
            )
        )
    if report["blocked_models"]:
        lines.extend(("", "## Blocked models", ""))
        for item in report["blocked_models"]:
            lines.append(f"- `{item['label']}`: {item['reason']}")
    if report["comparisons"]:
        lines.extend(("", "## Paired comparisons", ""))
        for comparison in report["comparisons"]:
            primary = comparison["candidate_minus_baseline"]["nDCG@10"]
            lines.append(
                "- `{candidate}` − `{baseline}`: ΔnDCG@10={delta}, "
                "95% bootstrap CI [{low}, {high}], paired randomization p={p}; "
                "decision: `{winner}`.".format(
                    candidate=comparison["candidate"],
                    baseline=comparison["baseline"],
                    delta=_format_number(primary["mean_difference"]),
                    low=_format_number(primary["bootstrap_ci_95_low"]),
                    high=_format_number(primary["bootstrap_ci_95_high"]),
                    p=_format_number(primary["paired_randomization_p_two_sided"]),
                    winner=comparison["winner"],
                )
            )
    lines.extend(
        (
            "",
            "## Protocol notes",
            "",
            "- Relevance is defined as qrel score > 0; zero-grade judgments are negatives.",
            "- Corpus and query embeddings are L2-normalized; ranking is exact cosine search.",
            "- Model-specific prefixes are explicit profiles, not inferred from model names.",
            "- The primary effectiveness measure is nDCG@10; MAP@100 and MRR@10 are secondary.",
            "- A winner requires both a 95% paired-bootstrap interval excluding zero and a two-sided paired-randomization p < 0.05.",
        )
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return markdown_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="Repeat for every local SentenceTransformer model.",
    )
    parser.add_argument(
        "--profile",
        action="append",
        default=None,
        metavar="LABEL=PROFILE",
        help=f"Profiles: {', '.join(sorted(PROFILE_PREFIXES))}.",
    )
    parser.add_argument(
        "--normalization", choices=("project", "raw"), default="project"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument(
        "--smoke-max-documents",
        type=int,
        help="Diagnostic-only corpus sampling that retains every selected positive document.",
    )
    parser.add_argument("--latency-queries", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--allow-missing-models", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0 or args.top_k <= 0 or args.latency_queries < 0:
        raise ValueError(
            "batch size/top-k must be positive and latency queries non-negative"
        )
    model_values = args.model or list(DEFAULT_MODELS)
    profile_values = args.profile or list(DEFAULT_PROFILES)
    specs = build_model_specs(model_values, profile_values)
    dataset = load_mteb_dataset(
        args.dataset,
        max_queries=args.max_queries,
        smoke_max_documents=args.smoke_max_documents,
        seed=args.seed,
    )
    runnable: list[ModelSpec] = []
    blocked = []
    for spec in specs:
        complete, reason = validate_local_model(spec.reference)
        if complete:
            runnable.append(spec)
        else:
            blocked.append(
                {"label": spec.label, "reference": spec.reference, "reason": reason}
            )
    if blocked and not args.allow_missing_models:
        reasons = "; ".join(f"{item['label']}: {item['reason']}" for item in blocked)
        raise RuntimeError(
            f"Cannot run a complete comparison because models are unavailable: {reasons}. "
            "Use --allow-missing-models only for an explicitly incomplete baseline run."
        )
    if not runnable:
        raise RuntimeError("No complete local models are available")

    device = args.device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    gpu_name = None
    cuda_runtime = None
    if device == "cuda":
        try:
            import torch

            gpu_name = torch.cuda.get_device_name(0)
            cuda_runtime = torch.version.cuda
        except Exception:
            pass

    results = []
    per_query: dict[str, dict[str, list[float]]] = {}
    for spec in runnable:
        print(
            f"Evaluating {spec.label} ({spec.profile}) from {spec.reference}",
            flush=True,
        )
        result, model_per_query = _evaluate_model(
            spec,
            dataset,
            dataset_dir=args.dataset.resolve(),
            normalization=args.normalization,
            device=device,
            batch_size=args.batch_size,
            top_k=max(100, args.top_k),
            cache_dir=args.cache_dir,
            latency_queries=args.latency_queries,
            show_progress=not args.no_progress,
        )
        results.append(result)
        per_query[spec.label] = model_per_query
    comparisons = _pairwise_comparisons(results, per_query, seed=args.seed)
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "normalization": args.normalization,
            "cosine_normalized": True,
            "exact_search": True,
            "positive_qrel_threshold": 0,
            "primary_metric": "nDCG@10",
            "requested_device": args.device,
            "resolved_device": device,
            "requested_batch_size": args.batch_size,
            "ranking_top_k": max(100, args.top_k),
            "max_queries": args.max_queries,
            "smoke_max_documents": args.smoke_max_documents,
            "latency_queries": args.latency_queries,
            "seed": args.seed,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sentence_transformers": _package_version("sentence-transformers"),
            "torch": _package_version("torch"),
            "gpu_name": gpu_name,
            "cuda_runtime": cuda_runtime,
        },
        "dataset": {
            "path": str(args.dataset.resolve()),
            "corpus_count": len(dataset.corpus_ids),
            "evaluated_query_count": len(dataset.query_ids),
            "excluded_queries_without_positive_qrels": dataset.excluded_queries_without_positive_qrels,
            "sampled": dataset.sampled,
            "license": "unknown (as declared by the downloaded dataset card)",
        },
        "blocked_models": blocked,
        "results": results,
        "comparisons": comparisons,
        "complete_requested_comparison": not blocked,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path = _write_markdown(report, args.output)
    print(f"JSON report: {args.output.resolve()}")
    print(f"Markdown report: {markdown_path.resolve()}")
    if blocked:
        print(
            "WARNING: comparison is incomplete because one or more models were blocked."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
