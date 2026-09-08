import atexit
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import uuid
from collections import deque

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

from src.config.index import appConfig
from src.config.logging import get_logger
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

# ── Type-aware weighted reranking with word boundaries ──────────────
_TABLE_KEYWORDS = re.compile(
    r"(?:جدول|ستون|سطر|مجموع|میانگین|حداقل|حداکثر|تعداد|فروش|قیمت|مبلغ)"
    r"|\b(?:table|column|row|sum|avg|min|max)\b",
    re.IGNORECASE,
)
_CODE_KEYWORDS = re.compile(
    r"(?:کد|تابع|کلاس)" r"|\b(?:function|class|def|import|code|script|api)\b",
    re.IGNORECASE,
)


def _reranker_load_settings() -> dict:
    """Return unified reranker load settings."""
    return {
        "model": appConfig["reranker_model"],
        "device": appConfig["reranker_device"],
        "local_files_only": appConfig["reranker_local_files_only"],
        "batch_size": int(appConfig.get("reranker_batch_size", 16)),
        "max_length": int(appConfig.get("reranker_max_length", 512)),
        "revision": appConfig.get("reranker_model_revision"),
        "dtype": appConfig.get("reranker_dtype", "auto"),
    }


def _extract_query_metadata(query: str) -> dict:
    """Extract lightweight query signals for type-aware scoring."""
    return {
        "expects_table": bool(_TABLE_KEYWORDS.search(query)),
        "expects_code": bool(_CODE_KEYWORDS.search(query)),
        "keywords": [
            w.strip()
            for w in re.split(r"[\s،,؛;]+", query.lower())
            if len(w.strip()) >= 2
        ][:10],
    }


def _first_defined(*values, default=None):
    return next((val for val in values if val is not None), default)


def _truncate_table_preserving_structure(table_text: str, max_chars: int = 4000) -> str:
    if not table_text or len(table_text) <= max_chars:
        return table_text
    lines = table_text.splitlines()
    structural = [
        line for line in lines if line.startswith(("[TABLE", "[SCHEMA]", "[CAPTION]"))
    ]
    rows = [line for line in lines if line.startswith("[ROW ")]

    if not structural and not rows:
        head_budget = int(max_chars * 0.7)
        tail_budget = max(0, max_chars - head_budget - 10)
        return f"{table_text[:head_budget].rstrip()}\n[…]\n{table_text[-tail_budget:].lstrip()}".strip()

    prefix = "\n".join(structural)
    remaining = max(0, max_chars - len(prefix) - 15)

    head_budget = int(remaining * 0.7)
    tail_budget = max(0, remaining - head_budget)

    head = "\n".join(rows)[:head_budget]
    tail = "\n".join(rows)[-tail_budget:] if tail_budget else ""

    return f"{prefix}\n{head}\n[…]\n{tail}".strip()


def prepare_reranker_text(chunk: dict, max_chars: int = 6000) -> str:
    """Prepare text representation for CrossEncoder preserving structure, context and tables.

    Guarantees strict total length <= max_chars.
    """
    original = (
        chunk.get("original_content")
        if isinstance(chunk.get("original_content"), dict)
        else {}
    )
    base_text = (
        original.get("text")
        if isinstance(original.get("text"), str) and original.get("text")
        else (chunk.get("text") or chunk.get("content") or "")
    )

    # 1. Context header extraction
    context_parts = []
    for key in ("section_path", "section_title", "table_caption", "embedding_prefix"):
        val = chunk.get(key) or original.get(key)
        if val and str(val).strip() not in context_parts:
            context_parts.append(str(val).strip())

    context = "\n".join(context_parts)

    # 2. Table extraction
    raw_tables = original.get("tables") or []
    if isinstance(raw_tables, str):
        raw_tables = [raw_tables]
    elif not isinstance(raw_tables, list):
        raw_tables = []

    table_str = "\n".join(str(t) for t in raw_tables if t).strip()

    # 3. Budget allocation
    remaining_budget = max_chars
    context_str = ""
    if context:
        context_str = f"[CONTEXT: {context}]\n"
        remaining_budget -= len(context_str)

    if table_str:
        table_budget = min(4000, max(1000, remaining_budget // 2))
        base_budget = max(0, remaining_budget - table_budget - 4)

        base_text_truncated = base_text[:base_budget].strip()
        table_truncated = _truncate_table_preserving_structure(
            table_str, max_chars=table_budget
        )
        combined = f"{context_str}{base_text_truncated}\n\n{table_truncated}".strip()
    else:
        base_text_truncated = base_text[: max(0, remaining_budget)].strip()
        combined = f"{context_str}{base_text_truncated}".strip()

    normalized = normalize_persian_text(combined)
    return normalized[:max_chars]


def _compute_final_score(
    chunk: dict,
    reranker_score: float,
    query_metadata: dict | None = None,
) -> float:
    """Weighted score fusion combining multiple relevance signals with Sigmoid & MinMax normalization."""
    score_type = appConfig.get("reranker_score_type", "auto")
    if score_type == "probability" or (
        score_type == "auto" and 0.0 <= reranker_score <= 1.0
    ):
        sig_reranker_score = float(reranker_score)
    else:
        sig_reranker_score = 1.0 / (
            1.0 + math.exp(-max(-20.0, min(20.0, float(reranker_score))))
        )

    raw_rrf = _first_defined(chunk.get("_rrf_score"), chunk.get("rrf_score"))
    if raw_rrf is not None:
        retrieval_score = min(1.0, max(0.0, float(raw_rrf) * 30.0))
    else:
        retrieval_score = min(1.0, max(0.0, float(chunk.get("similarity") or 0.0)))

    section_bonus = 0.0
    if query_metadata and chunk.get("section_path"):
        section_lower = str(chunk["section_path"]).lower()
        if any(kw in section_lower for kw in query_metadata.get("keywords", [])):
            section_bonus = 1.0

    type_bonus = 0.0
    chunk_types = chunk.get("type") or []
    if isinstance(chunk_types, str):
        chunk_types = [chunk_types]
    chunk_types_lower = {str(t).lower() for t in chunk_types}
    if query_metadata:
        if (
            query_metadata.get("expects_table") and "table" in chunk_types_lower
        ) or (query_metadata.get("expects_code") and "code" in chunk_types_lower):
            type_bonus = 1.0

    recency_score = min(1.0, max(0.0, float(chunk.get("_recency_score") or 0.0)))

    final = (
        0.55 * sig_reranker_score
        + 0.25 * retrieval_score
        + 0.08 * section_bonus
        + 0.07 * type_bonus
        + 0.05 * recency_score
    )
    return final


class MultilingualReranker:
    """Lazy CrossEncoder reranker with safe no-model and CPU fallbacks."""

    def __init__(self):
        self._model = None
        self._load_attempted = False
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self.device = None

    def _load(self):
        if self._load_attempted:
            return self._model
        with self._load_lock:
            if self._load_attempted:
                return self._model
            self._load_attempted = True
            try:
                import torch
                from sentence_transformers import CrossEncoder

                settings = _reranker_load_settings()
                requested_device = settings["device"]
                if requested_device == "auto":
                    if torch.cuda.is_available():
                        total_vram_gb = torch.cuda.get_device_properties(
                            0
                        ).total_memory / (1024**3)
                        embedding_uses_cuda = appConfig[
                            "embedding_device"
                        ] == "auto" or appConfig["embedding_device"].startswith("cuda")
                        if embedding_uses_cuda and total_vram_gb < 10:
                            device = "cpu"
                            logger.warning(
                                "reranker_auto_selected_cpu_for_shared_low_vram",
                                total_vram_gb=round(total_vram_gb, 2),
                                embedding_device=appConfig["embedding_device"],
                            )
                        else:
                            device = "cuda"
                    else:
                        device = "cpu"
                elif (
                    requested_device.startswith("cuda")
                    and not torch.cuda.is_available()
                ):
                    device = "cpu"
                else:
                    device = requested_device

                logger.info(
                    "reranker_loading_started",
                    model=settings["model"],
                    requested_device=requested_device,
                    selected_device=device,
                    batch_size=settings["batch_size"],
                )
                kwargs = {
                    "model_name_or_path": settings["model"],
                    "device": device,
                    "max_length": settings["max_length"],
                    "local_files_only": settings["local_files_only"],
                }
                if settings.get("revision"):
                    kwargs["revision"] = settings["revision"]

                if device.startswith("cuda"):
                    kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
                try:
                    self._model = CrossEncoder(**kwargs)
                except Exception as exc:
                    if device.startswith("cuda"):
                        logger.warning(
                            "reranker_cuda_load_failed_trying_cpu",
                            model=settings["model"],
                            error=str(exc),
                        )
                        kwargs["device"] = "cpu"
                        kwargs.pop("model_kwargs", None)
                        self._model = CrossEncoder(**kwargs)
                        device = "cpu"
                    else:
                        raise
                self.device = device
                logger.info(
                    "reranker_loaded",
                    model=settings["model"],
                    device=device,
                )
            except Exception as exc:
                logger.warning(
                    "reranker_unavailable_using_retrieval_order",
                    model=appConfig["reranker_model"],
                    local_files_only=appConfig["reranker_local_files_only"],
                    error=str(exc),
                )
                self._model = None
            return self._model

    def rerank(self, query, chunks, top_n):
        if not chunks or top_n <= 0:
            return []
        model = self._load()
        if model is None:
            return chunks[:top_n]

        try:
            normalized_query = normalize_persian_text(query)
            pairs = [
                (normalized_query, prepare_reranker_text(chunk)) for chunk in chunks
            ]
            with self._predict_lock:
                scores = model.predict(
                    pairs,
                    batch_size=appConfig["reranker_batch_size"],
                    show_progress_bar=False,
                )
            if len(scores) != len(chunks):
                raise ValueError(
                    f"Reranker prediction length mismatch: got {len(scores)} scores for {len(chunks)} chunks"
                )

            ranked = []
            query_meta = _extract_query_metadata(query)
            for chunk, score in zip(chunks, scores, strict=True):
                enriched = dict(chunk)
                enriched["_reranker_score"] = float(score)
                enriched["_final_score"] = _compute_final_score(
                    enriched,
                    float(score),
                    query_meta,
                )
                ranked.append(enriched)
            ranked.sort(
                key=lambda item: item["_final_score"],
                reverse=True,
            )
            return ranked[:top_n]
        except Exception as exc:
            logger.warning(
                "reranker_prediction_failed_using_retrieval_order",
                error=str(exc),
                exc_info=True,
            )
            return chunks[:top_n]


class IsolatedMultilingualReranker:
    """Persistent one-worker reranker that cannot crash the API process."""

    def __init__(self):
        self._process = None
        self._process_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._responses = queue.Queue()
        self._stderr_tail = deque(maxlen=40)
        atexit.register(self.close)

    def _read_responses(self, process, resp_queue, stderr_tail):
        try:
            for line in process.stdout:
                try:
                    resp_queue.put(json.loads(line))
                except json.JSONDecodeError:
                    stderr_tail.append(f"invalid protocol response: {line[:500]}")
        finally:
            resp_queue.put(
                {
                    "ok": False,
                    "error": ("reranker worker exited with code " f"{process.poll()}"),
                }
            )

    def _read_stderr(self, process, stderr_tail):
        for line in process.stderr:
            stderr_tail.append(line.rstrip())

    def _get_process(self):
        with self._process_lock:
            if self._process is None or self._process.poll() is not None:
                env = os.environ.copy()
                env.update(
                    {
                        "USE_TF": "0",
                        "USE_TORCH": "1",
                        "TRANSFORMERS_NO_TF": "1",
                        "PYTHONUTF8": "1",
                    }
                )
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._responses = queue.Queue()
                self._stderr_tail.clear()
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "src.rag.retrieval.reranker_worker",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    cwd=os.getcwd(),
                    creationflags=creationflags,
                )
                threading.Thread(
                    target=self._read_responses,
                    args=(self._process, self._responses, self._stderr_tail),
                    daemon=True,
                ).start()
                threading.Thread(
                    target=self._read_stderr,
                    args=(self._process, self._stderr_tail),
                    daemon=True,
                ).start()
                logger.info(
                    "isolated_reranker_worker_created",
                    pid=self._process.pid,
                    timeout_seconds=appConfig["reranker_timeout_seconds"],
                )
            return self._process

    def _discard_process(self):
        with self._process_lock:
            process = self._process
            self._process = None
        if process is None:
            return

        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except (AttributeError, OSError):
                pass

    def close(self):
        self._discard_process()

    def rerank(self, query, chunks, top_n):
        if not chunks or top_n <= 0:
            return []

        settings = _reranker_load_settings()
        normalized_query = normalize_persian_text(query)
        texts = [prepare_reranker_text(chunk) for chunk in chunks]

        with self._request_lock:
            try:
                logger.info(
                    "isolated_reranker_request_started",
                    candidate_count=len(chunks),
                    top_n=top_n,
                    requested_device=settings["device"],
                )
                process = self._get_process()
                request_id = str(uuid.uuid4())
                payload = {
                    "id": request_id,
                    "query": normalized_query,
                    "texts": texts,
                    "settings": settings,
                }
                process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                process.stdin.flush()
                response = self._responses.get(
                    timeout=appConfig["reranker_timeout_seconds"],
                )
                if response.get("id") not in {None, request_id}:
                    raise RuntimeError("reranker protocol response id mismatch")
                if not response.get("ok"):
                    error = response.get("error") or "unknown worker failure"
                    if self._stderr_tail:
                        error = f"{error}; worker stderr: {self._stderr_tail[-1]}"
                    raise RuntimeError(error)
                scores = response["scores"]
                if len(scores) != len(chunks):
                    raise RuntimeError(
                        f"Reranker worker response score count mismatch: got {len(scores)} for {len(chunks)} chunks"
                    )
                actual_device = response["device"]
                ranked = []
                query_meta = _extract_query_metadata(query)
                for chunk, score in zip(chunks, scores, strict=True):
                    enriched = dict(chunk)
                    enriched["_reranker_score"] = float(score)
                    enriched["_final_score"] = _compute_final_score(
                        enriched,
                        float(score),
                        query_meta,
                    )
                    ranked.append(enriched)
                ranked.sort(
                    key=lambda item: item["_final_score"],
                    reverse=True,
                )
                ranked = ranked[:top_n]
                logger.info(
                    "isolated_reranker_request_completed",
                    candidate_count=len(chunks),
                    result_count=len(ranked),
                    device=actual_device,
                )
                return ranked
            except queue.Empty:
                logger.error(
                    "isolated_reranker_timed_out_using_retrieval_order",
                    timeout_seconds=appConfig["reranker_timeout_seconds"],
                )
            except Exception as exc:
                logger.warning(
                    "isolated_reranker_failed_using_retrieval_order",
                    error=str(exc),
                    exc_info=True,
                )
            self._discard_process()
            return chunks[:top_n]


_reranker = (
    IsolatedMultilingualReranker()
    if appConfig["reranker_isolate_process"]
    else MultilingualReranker()
)


def rerank_chunks(query, chunks, top_n):
    return _reranker.rerank(query, chunks, top_n)
