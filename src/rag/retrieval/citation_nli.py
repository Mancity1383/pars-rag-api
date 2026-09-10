"""Lazy multilingual NLI scoring for claim-level citation verification."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from src.config.logging import get_logger

logger = get_logger(__name__)

# Bound both lazy loading and inference. A timed-out native call cannot be
# killed safely, so at most one daemon worker per cached scorer remains active.
_SCORING_TIMEOUT_SECONDS = 10.0

# Avoid importing TensorFlow through Transformers in this PyTorch-only service.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


@dataclass(frozen=True)
class NLIScore:
    entailment: float
    neutral: float
    contradiction: float


class SemanticScorer(Protocol):
    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> list[NLIScore] | None: ...


class CitationNLIScorer:
    """Load a local NLI model once and score evidence/claim pairs in batches."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        local_files_only: bool = True,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        self.model_name = str(model_name).strip()
        self.device = str(device).strip() or "cpu"
        self.local_files_only = bool(local_files_only)
        self.max_length = max(64, min(1024, int(max_length)))
        self.batch_size = max(1, min(64, int(batch_size)))
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._label_indices: dict[str, int] | None = None
        self._load_failed = False
        self._lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._worker_lock = threading.Lock()

    @staticmethod
    def _resolve_label_indices(model: Any) -> dict[str, int]:
        config = getattr(model, "config", None)
        raw_mapping = getattr(config, "id2label", {}) or {}
        resolved: dict[str, int] = {}
        for raw_index, raw_label in raw_mapping.items():
            label = str(raw_label).casefold()
            index = int(raw_index)
            if "entail" in label:
                resolved["entailment"] = index
            elif "contra" in label:
                resolved["contradiction"] = index
            elif "neutral" in label:
                resolved["neutral"] = index
        if len(resolved) == 3:
            return resolved
        raw_reverse = getattr(config, "label2id", {}) or {}
        for raw_label, raw_index in raw_reverse.items():
            label = str(raw_label).casefold()
            if "entail" in label:
                resolved["entailment"] = int(raw_index)
            elif "contra" in label:
                resolved["contradiction"] = int(raw_index)
            elif "neutral" in label:
                resolved["neutral"] = int(raw_index)
        if len(resolved) == 3 and len(set(resolved.values())) == 3:
            return resolved
        raise ValueError("NLI model does not expose recognizable entailment labels")

    def _ensure_loaded(self) -> bool:
        if self._model is not None and self._tokenizer is not None:
            return True
        if self._load_failed or not self.model_name:
            return False
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return True
            if self._load_failed:
                return False
            try:
                import torch
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                label_indices = self._resolve_label_indices(model)
                model.to(self.device)
                model.eval()
                self._torch = torch
                self._tokenizer = tokenizer
                self._model = model
                self._label_indices = label_indices
                logger.info(
                    "citation_nli_model_loaded",
                    model=self.model_name,
                    device=self.device,
                )
                return True
            except Exception as exc:
                self._load_failed = True
                logger.error(
                    "citation_nli_model_unavailable",
                    model=self.model_name,
                    error=str(exc),
                )
                return False

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> list[NLIScore] | None:
        """Score ``(evidence premise, answer claim hypothesis)`` pairs."""

        if not pairs:
            return []
        if not self._worker_lock.acquire(blocking=False):
            return None
        completed = threading.Event()
        result: list[list[NLIScore] | None] = [None]
        # Copy caller-owned input before it can outlive this invocation.
        pending = tuple(pairs)

        def run() -> None:
            try:
                result[0] = self._score_pairs(pending)
            except Exception as exc:
                logger.error("citation_nli_scoring_failed", error=str(exc))
            finally:
                self._worker_lock.release()
                completed.set()

        worker = threading.Thread(target=run, daemon=True, name="citation-nli")
        try:
            worker.start()
        except Exception:
            self._worker_lock.release()
            return None
        if not completed.wait(_SCORING_TIMEOUT_SECONDS):
            logger.warning("citation_nli_scoring_timeout")
            return None
        return result[0]

    def _score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> list[NLIScore] | None:
        if not pairs:
            return []
        if not self._ensure_loaded():
            return None
        tokenizer = self._tokenizer
        model = self._model
        torch = self._torch
        label_indices = self._label_indices
        if tokenizer is None or model is None or torch is None or label_indices is None:
            return None
        try:
            results: list[NLIScore] = []
            with self._predict_lock, torch.inference_mode():
                for start in range(0, len(pairs), self.batch_size):
                    batch = pairs[start : start + self.batch_size]
                    premises = [str(pair[0]) for pair in batch]
                    hypotheses = [str(pair[1]) for pair in batch]
                    untruncated = tokenizer(
                        premises,
                        hypotheses,
                        padding=False,
                        truncation=False,
                    )
                    if any(
                        len(ids) > self.max_length for ids in untruncated["input_ids"]
                    ):
                        logger.warning("citation_nli_input_exceeds_limit")
                        return None
                    encoded = tokenizer(
                        premises,
                        hypotheses,
                        padding=True,
                        truncation=False,
                        return_tensors="pt",
                    )
                    encoded = {
                        key: value.to(self.device) for key, value in encoded.items()
                    }
                    probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu()
                    results.extend(
                        NLIScore(
                            entailment=float(row[label_indices["entailment"]]),
                            neutral=float(row[label_indices["neutral"]]),
                            contradiction=float(row[label_indices["contradiction"]]),
                        )
                        for row in probabilities
                    )
            return results
        except Exception as exc:
            logger.error("citation_nli_scoring_failed", error=str(exc))
            return None


_default_scorers: dict[tuple[str, str, bool, int, int], CitationNLIScorer] = {}
_default_scorer_lock = threading.Lock()


def get_citation_nli_scorer(config: dict[str, Any]) -> CitationNLIScorer:
    key = (
        str(config.get("citation_nli_model") or ""),
        str(config.get("citation_nli_device") or "cpu"),
        bool(config.get("citation_nli_local_files_only", True)),
        int(config.get("citation_nli_max_length", 512)),
        int(config.get("citation_nli_batch_size", 16)),
    )
    with _default_scorer_lock:
        scorer = _default_scorers.get(key)
        if scorer is None:
            scorer = CitationNLIScorer(
                model_name=key[0],
                device=key[1],
                local_files_only=key[2],
                max_length=key[3],
                batch_size=key[4],
            )
            _default_scorers[key] = scorer
    return scorer


__all__ = [
    "CitationNLIScorer",
    "NLIScore",
    "SemanticScorer",
    "get_citation_nli_scorer",
]
