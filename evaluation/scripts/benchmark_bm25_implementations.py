"""Reproducible effectiveness and efficiency benchmark for BM25 engines.

The benchmark deliberately feeds identical project-generated tokens to every
engine.  This isolates scorer/index differences from tokenizer quality.  Each
engine runs in a fresh, single-core subprocess so peak RSS and latency are not
contaminated by indexes constructed earlier in the same interpreter.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = ROOT / ".benchmarks"
DEPENDENCIES = BENCHMARK_ROOT / "deps"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DEPENDENCIES) not in sys.path:
    # Preserve project-pinned NumPy/SciPy; benchmark-only packages are fallback.
    sys.path.append(str(DEPENDENCIES))

CONTROLLED_SYSTEMS = ("project_bm25", "rank_bm25", "bm25s_lucene")
DEFAULT_TOKENIZER_SYSTEMS = ("rank_bm25_whitespace", "bm25s_default")
SYSTEMS = CONTROLLED_SYSTEMS + DEFAULT_TOKENIZER_SYSTEMS
MEASURE_NAMES = ("nDCG@10", "R@100", "RR@10", "AP@100")
IDENTIFIER_SLICES = {
    0: "exact_ascii",
    1: "persian_digits",
    2: "lowercase",
    3: "partial_without_delimiters",
    4: "alternate_delimiters",
    5: "trailing_punctuation",
}


def _persian_digits(value: str) -> str:
    return value.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


def _ensure_identifier_dataset(dataset_dir: Path) -> None:
    """Create a deterministic, company-data-free identifier retrieval suite."""

    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = dataset_dir / "qrels" / "test.tsv"
    if corpus_path.exists() and queries_path.exists() and qrels_path.exists():
        return
    dataset_dir.mkdir(parents=True, exist_ok=True)
    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    documents = 5_000
    queries = 600
    with corpus_path.open("w", encoding="utf-8") as corpus_stream:
        for index in range(documents):
            year = 1400 + index % 5
            serial = f"{index:05d}"
            identifier = f"CTR-{year}-{serial}"
            row = {
                "_id": f"doc-{index}",
                "title": "پرونده قرارداد آزمایشی",
                "text": (
                    f"شناسه قرارداد {identifier} است. وضعیت پرونده فعال و "
                    f"واحد مسئول {index % 50} است."
                ),
                "metadata": {},
            }
            corpus_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with queries_path.open("w", encoding="utf-8") as query_stream, qrels_path.open(
        "w", encoding="utf-8"
    ) as qrels_stream:
        qrels_stream.write("query-id\tcorpus-id\tscore\n")
        for query_index in range(queries):
            document_index = (query_index * 7) % documents
            year = 1400 + document_index % 5
            serial = f"{document_index:05d}"
            identifier = f"CTR-{year}-{serial}"
            variant = query_index % 6
            if variant == 0:
                text = f"وضعیت قرارداد {identifier} چیست؟"
            elif variant == 1:
                text = f"پیگیری {_persian_digits(identifier)}"
            elif variant == 2:
                text = f"شناسه {identifier.lower()}"
            elif variant == 3:
                text = f"قرارداد {year} {serial}"
            elif variant == 4:
                text = f"پرونده CTR/{year}/{serial}"
            else:
                text = f"اطلاعات {identifier}."
            query_id = f"query-{query_index}"
            query_stream.write(
                json.dumps(
                    {"_id": query_id, "text": text, "metadata": {}},
                    ensure_ascii=False,
                )
                + "\n"
            )
            qrels_stream.write(f"{query_id}\tdoc-{document_index}\t1\n")


def _load_dataset(dataset_dir: Path) -> tuple[list[str], list[str], dict, dict]:
    corpus: dict[str, str] = {}
    with (dataset_dir / "corpus.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = "\n".join(
                value.strip()
                for value in (str(row.get("title") or ""), str(row.get("text") or ""))
                if value.strip()
            )

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row["text"])

    qrels: dict[str, dict[str, int]] = {}
    with (dataset_dir / "qrels" / "test.tsv").open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            query_id, doc_id, relevance = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(relevance)

    filtered_queries = {
        query_id: queries[query_id]
        for query_id in qrels
        if query_id in queries
    }
    return list(corpus), list(corpus.values()), filtered_queries, qrels


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _deep_size(value: Any, seen: set[int] | None = None) -> int:
    seen = seen or set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    size = sys.getsizeof(value)
    if hasattr(value, "nbytes"):
        try:
            return max(size, int(value.nbytes))
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        size += sum(
            _deep_size(key, seen) + _deep_size(item, seen)
            for key, item in value.items()
        )
    elif isinstance(value, (list, tuple, set, frozenset)):
        size += sum(_deep_size(item, seen) for item in value)
    return size


def _project_index_size(engine: Any) -> int:
    return _deep_size(
        {
            "tokenized_documents": engine.tokenized_documents,
            "document_lengths": engine.document_lengths,
            "term_frequencies": engine.term_frequencies,
            "idf": engine.idf,
        }
    )


def _rank_index_size(engine: Any) -> int:
    return _deep_size(
        {
            "doc_freqs": engine.doc_freqs,
            "doc_len": engine.doc_len,
            "idf": engine.idf,
        }
    )


def _bm25s_index_size(engine: Any) -> int:
    return _deep_size({"scores": engine.scores, "vocab": engine.vocab_dict})


def _worker(
    system: str,
    dataset_dir: Path,
    output: Path,
    *,
    top_k: int,
    repeats: int,
) -> None:
    import numpy as np
    import psutil

    process = psutil.Process()
    try:
        affinity = process.cpu_affinity()
        if affinity:
            process.cpu_affinity([affinity[0]])
    except (AttributeError, OSError, ValueError):
        pass

    from src.rag.retrieval.text_signals import tokenize_preserving_identifiers

    bm25s_module = None
    if system in {"bm25s_lucene", "bm25s_default"}:
        import bm25s as bm25s_module

    document_ids, documents, queries, _qrels = _load_dataset(dataset_dir)
    query_items = list(queries.items())
    token_count = 0
    tokenization_seconds: float | None = None
    rss_before_index = process.memory_info().rss

    index_started = time.perf_counter()
    if system == "project_bm25":
        from src.rag.retrieval.bm25 import BM25Okapi

        engine = BM25Okapi(documents, k1=1.5, b=0.75, k3=8.0)

        def search_project(query: str):
            return engine.rank(query, limit=top_k)

        search = search_project
        index_size = _project_index_size(engine)
        token_count = sum(engine.document_lengths)
    else:
        tokenize_started = time.perf_counter()
        if system == "rank_bm25_whitespace":
            corpus_tokens = [text.casefold().split() for text in documents]

            def tokenize_whitespace(query: str) -> list[str]:
                return query.casefold().split()

            tokenize_query = tokenize_whitespace
            tokenizer_name = "lowercase whitespace split (rank-bm25 README baseline)"
        elif system == "bm25s_default":
            assert bm25s_module is not None
            corpus_tokens = bm25s_module.tokenize(
                documents,
                lower=True,
                stopwords=None,
                return_ids=False,
                show_progress=False,
            )

            def tokenize_bm25s_default(query: str) -> list[str]:
                return bm25s_module.tokenize(
                    query,
                    lower=True,
                    stopwords=None,
                    return_ids=False,
                    show_progress=False,
                )[0]

            tokenize_query = tokenize_bm25s_default
            tokenizer_name = "bm25s default regex tokenizer without stopword removal"
        else:
            corpus_tokens = [tokenize_preserving_identifiers(text) for text in documents]

            def tokenize_project(query: str) -> list[str]:
                return tokenize_preserving_identifiers(query)

            tokenize_query = tokenize_project
            tokenizer_name = "project identifier-preserving Persian analyzer"
        tokenization_seconds = time.perf_counter() - tokenize_started
        token_count = sum(map(len, corpus_tokens))
        engine_started = time.perf_counter()
        if system in {"rank_bm25", "rank_bm25_whitespace"}:
            from rank_bm25 import BM25Okapi as RankBM25Okapi

            engine = RankBM25Okapi(corpus_tokens, k1=1.5, b=0.75)

            def search_rank_bm25(query: str):
                scores = np.asarray(
                    engine.get_scores(tokenize_query(query)),
                    dtype=np.float64,
                )
                order = np.argsort(-scores, kind="stable")[:top_k]
                return [(int(index), float(scores[index])) for index in order]

            search = search_rank_bm25
            index_size = _rank_index_size(engine)
        elif system in {"bm25s_lucene", "bm25s_default"}:
            assert bm25s_module is not None
            engine = bm25s_module.BM25(
                k1=1.5,
                b=0.75,
                method="lucene",
                backend="numpy",
                csc_backend="numpy",
            )
            engine.index(corpus_tokens, show_progress=False)

            def search_bm25s(query: str):
                result = engine.retrieve(
                    [tokenize_query(query)],
                    k=top_k,
                    show_progress=False,
                    n_threads=0,
                    backend_selection="numpy",
                )
                return [
                    (int(index), float(score))
                    for index, score in zip(
                        result.documents[0], result.scores[0], strict=True
                    )
                ]

            search = search_bm25s
            index_size = _bm25s_index_size(engine)
        else:
            raise ValueError(f"unknown benchmark system: {system}")
        engine_seconds = time.perf_counter() - engine_started

    total_index_seconds = time.perf_counter() - index_started
    rss_after_index = process.memory_info().rss
    if system == "project_bm25":
        engine_seconds = total_index_seconds

    for _query_id, query in query_items[: min(10, len(query_items))]:
        search(query)

    timings_ms: list[float] = []
    run: dict[str, dict[str, float]] = {}
    randomizer = random.Random(20260823)
    gc.collect()
    gc.disable()
    try:
        for repeat in range(repeats):
            order = list(range(len(query_items)))
            randomizer.shuffle(order)
            for position in order:
                query_id, query = query_items[position]
                started = time.perf_counter_ns()
                ranked = search(query)
                timings_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
                if repeat == 0:
                    run[query_id] = {
                        document_ids[document_index]: score
                        for document_index, score in ranked
                    }
    finally:
        gc.enable()

    elapsed_seconds = sum(timings_ms) / 1000.0
    payload = {
        "system": system,
        "tokenizer": (
            "project identifier-preserving Persian analyzer"
            if system == "project_bm25"
            else tokenizer_name
        ),
        "documents": len(documents),
        "queries": len(query_items),
        "tokens": token_count,
        "tokenization_seconds": tokenization_seconds,
        "engine_index_seconds": engine_seconds,
        "total_index_seconds": total_index_seconds,
        "estimated_index_mb": index_size / (1024.0 * 1024.0),
        "rss_before_index_mb": rss_before_index / (1024.0 * 1024.0),
        "rss_after_index_mb": rss_after_index / (1024.0 * 1024.0),
        "rss_index_delta_mb": (rss_after_index - rss_before_index)
        / (1024.0 * 1024.0),
        "latency_ms": {
            "mean": statistics.fmean(timings_ms),
            "median": statistics.median(timings_ms),
            "p95": _percentile(timings_ms, 0.95),
            "p99": _percentile(timings_ms, 0.99),
        },
        "qps": len(timings_ms) / elapsed_seconds,
        "repeats": repeats,
        "run": run,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _monitor_worker(command: list[str], output: Path) -> dict[str, Any]:
    import psutil

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    observed_peak = 0
    monitored = psutil.Process(process.pid)
    while process.poll() is None:
        try:
            observed_peak = max(observed_peak, monitored.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.01)
    stdout, stderr = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(
            f"benchmark worker failed ({process.returncode})\n{stdout}\n{stderr}"
        )
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload["peak_rss_mb"] = observed_peak / (1024.0 * 1024.0)
    output.unlink(missing_ok=True)
    return payload


def _evaluate(qrels: dict, run: dict) -> tuple[dict, dict]:
    import ir_measures
    from ir_measures import AP, RR, Recall, nDCG

    measures = [nDCG @ 10, Recall @ 100, RR @ 10, AP @ 100]
    aggregate = {
        str(measure): float(value)
        for measure, value in ir_measures.calc_aggregate(measures, qrels, run).items()
    }
    per_query: dict[str, dict[str, float]] = {name: {} for name in MEASURE_NAMES}
    for score in ir_measures.iter_calc(measures, qrels, run):
        per_query[str(score.measure)][str(score.query_id)] = float(score.value)
    return aggregate, per_query


def _bootstrap_ci(values: list[float], *, samples: int = 10_000) -> list[float]:
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    randomizer = np.random.default_rng(20260823)
    means = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 500):
        width = min(500, samples - start)
        indices = randomizer.integers(0, len(array), size=(width, len(array)))
        means[start : start + width] = array[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def _paired_comparison(project: dict, candidate: dict) -> dict:
    import numpy as np

    comparison: dict[str, Any] = {}
    randomizer = np.random.default_rng(20260823)
    for measure in MEASURE_NAMES:
        query_ids = sorted(set(project[measure]) & set(candidate[measure]))
        deltas = np.asarray(
            [project[measure][qid] - candidate[measure][qid] for qid in query_ids],
            dtype=np.float64,
        )
        observed = float(deltas.mean())
        extreme = 0
        permutations = 10_000
        for start in range(0, permutations, 500):
            width = min(500, permutations - start)
            signs = randomizer.choice((-1.0, 1.0), size=(width, len(deltas)))
            extreme += int((np.abs((signs * deltas).mean(axis=1)) >= abs(observed)).sum())
        comparison[measure] = {
            "project_minus_candidate": observed,
            "bootstrap_95ci": _bootstrap_ci(deltas.tolist()),
            "paired_randomization_p": (extreme + 1) / (permutations + 1),
        }
    return comparison


def _identifier_slice_metrics(per_query: dict[str, dict[str, float]]) -> dict:
    slices: dict[str, dict[str, float]] = {}
    for slice_index, slice_name in IDENTIFIER_SLICES.items():
        slices[slice_name] = {}
        for measure in MEASURE_NAMES:
            values = [
                value
                for query_id, value in per_query[measure].items()
                if int(query_id.rsplit("-", 1)[-1]) % len(IDENTIFIER_SLICES)
                == slice_index
            ]
            slices[slice_name][measure] = statistics.fmean(values)
    return slices


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS)
    parser.add_argument("--worker", choices=SYSTEMS)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    dataset_dir = BENCHMARK_ROOT / "datasets" / args.dataset
    if args.dataset == "identifier-edge":
        _ensure_identifier_dataset(dataset_dir)

    if args.worker:
        if args.worker_output is None:
            raise ValueError("--worker-output is required in worker mode")
        _worker(
            args.worker,
            dataset_dir,
            args.worker_output,
            top_k=args.top_k,
            repeats=args.repeats,
        )
        return

    _document_ids, _documents, _queries, qrels = _load_dataset(dataset_dir)
    systems: dict[str, Any] = {}
    per_query: dict[str, Any] = {}
    worker_dir = BENCHMARK_ROOT / "workers"
    selected_systems = tuple(args.systems or CONTROLLED_SYSTEMS)
    for system in selected_systems:
        worker_output = worker_dir / f"{args.dataset}-{system}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--dataset",
            args.dataset,
            "--top-k",
            str(args.top_k),
            "--repeats",
            str(args.repeats),
            "--worker",
            system,
            "--worker-output",
            str(worker_output),
        ]
        payload = _monitor_worker(command, worker_output)
        run = payload.pop("run")
        aggregate, per_query[system] = _evaluate(qrels, run)
        payload["effectiveness"] = {
            measure: {
                "mean": value,
                "bootstrap_95ci": _bootstrap_ci(
                    list(per_query[system][measure].values())
                ),
            }
            for measure, value in aggregate.items()
        }
        if args.dataset == "identifier-edge":
            payload["identifier_slices"] = _identifier_slice_metrics(
                per_query[system]
            )
        systems[system] = payload

    report = {
        "protocol": {
            "dataset": args.dataset,
            "top_k": args.top_k,
            "timing_repeats": args.repeats,
            "threads": 1,
            "warmup_queries": 10,
            "tokenizer_control": (
                "controlled engines share project tokens; explicitly named default "
                "systems use their documented baseline tokenizers"
            ),
            "quality_metrics": list(MEASURE_NAMES),
            "confidence": "query bootstrap, 10000 samples, 95% percentile CI",
            "significance": "two-sided paired randomization, 10000 permutations",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "bm25s": _package_version("bm25s"),
            "rank_bm25": _package_version("rank-bm25"),
            "ir_measures": _package_version("ir-measures"),
        },
        "systems": systems,
        "paired_vs_project": {
            candidate: _paired_comparison(
                per_query["project_bm25"], per_query[candidate]
            )
            for candidate in selected_systems
            if candidate != "project_bm25"
        },
    }
    output = args.output or (
        BENCHMARK_ROOT / "results" / f"bm25-{args.dataset}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
