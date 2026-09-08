"""Lazy multilingual NLI scoring for claim-level citation verification."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from src.config.logging import get_logger

logger = get_logger(__name__)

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
    ) -> None:
        self.model_name = str(model_name).strip()
        self.device = str(device).strip() or "cpu"
        self.local_files_only = bool(local_files_only)
        self.max_length = max(64, min(1024, int(max_length)))
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._label_indices: dict[str, int] | None = None
        self._load_failed = False
        self._lock = threading.Lock()
        self._predict_lock = threading.Lock()

    @staticmethod
    def _resolve_label_indices(model: Any) -> dict[str, int]:
        raw_mapping = getattr(getattr(model, "config", None), "id2label", {}) or {}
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

        # The configured multilingual MiniLM NLI model publishes this order.
        model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
        if model_type == "xlm-roberta" and len(raw_mapping) == 3:
            return {"entailment": 0, "neutral": 1, "contradiction": 2}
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
        if not self._ensure_loaded():
            return None
        tokenizer = self._tokenizer
        model = self._model
        torch = self._torch
        label_indices = self._label_indices
        if tokenizer is None or model is None or torch is None or label_indices is None:
            return None
        try:
            premises = [str(pair[0]) for pair in pairs]
            hypotheses = [str(pair[1]) for pair in pairs]
            encoded = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self._predict_lock, torch.inference_mode():
                probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu()
            return [
                NLIScore(
                    entailment=float(row[label_indices["entailment"]]),
                    neutral=float(row[label_indices["neutral"]]),
                    contradiction=float(row[label_indices["contradiction"]]),
                )
                for row in probabilities
            ]
        except Exception as exc:
            logger.error("citation_nli_scoring_failed", error=str(exc))
            return None


_default_scorer: CitationNLIScorer | None = None
_default_scorer_lock = threading.Lock()


def get_citation_nli_scorer(config: dict[str, Any]) -> CitationNLIScorer:
    global _default_scorer
    if _default_scorer is None:
        with _default_scorer_lock:
            if _default_scorer is None:
                _default_scorer = CitationNLIScorer(
                    model_name=str(config.get("citation_nli_model") or ""),
                    device=str(config.get("citation_nli_device") or "cpu"),
                    local_files_only=bool(
                        config.get("citation_nli_local_files_only", True)
                    ),
                )
    return _default_scorer


__all__ = [
    "CitationNLIScorer",
    "NLIScore",
    "SemanticScorer",
    "get_citation_nli_scorer",
]
