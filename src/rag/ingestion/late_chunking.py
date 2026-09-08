"""Late Chunking interface — experimental.

Late Chunking embeds an entire document (or large section) with a
long-context model first, then extracts per-chunk embeddings from the
contextualized token representations.

The current embedding model (tooka-sbert-fa-large, 512 max tokens) does
not support long-context encoding. This module provides the interface
and feature flag so that a future adapter can be plugged in without
modifying the ingestion pipeline.

Gated behind LATE_CHUNKING_ENABLED (default: false).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LateChunkEmbedding:
    """Embedding produced by late chunking."""

    chunk_index: int
    start_token: int
    end_token: int
    embedding: list[float]


class LateChunker(ABC):
    """Abstract base class for late chunking implementations."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the underlying long-context model is loaded."""
        raise NotImplementedError

    @abstractmethod
    def embed_and_chunk(
        self,
        full_text: str,
        chunk_boundaries: list[tuple[int, int]],
        *,
        document_id: str | None = None,
    ) -> list[LateChunkEmbedding]:
        """Embed the full text and extract per-chunk embeddings.

        Parameters
        ----------
        full_text : str
            The complete document or section text.
        chunk_boundaries : list[tuple[int, int]]
            (start_char, end_char) boundaries for each chunk.
        document_id : str, optional
            For logging/tracing.

        Returns
        -------
        list[LateChunkEmbedding]
            One embedding per chunk boundary.
        """
        del full_text, chunk_boundaries, document_id
        raise NotImplementedError


class NoOpLateChunker(LateChunker):
    """Placeholder implementation — always falls back to standard embedding."""

    def is_available(self) -> bool:
        return False

    def embed_and_chunk(
        self,
        full_text: str,
        chunk_boundaries: list[tuple[int, int]],
        *,
        document_id: str | None = None,
    ) -> list[LateChunkEmbedding]:
        del full_text, chunk_boundaries
        logger.debug(
            "late_chunking_not_available_using_standard_embedding",
            document_id=document_id,
        )
        return []


def get_late_chunker() -> LateChunker:
    """Factory: return the active late chunker or the no-op fallback."""
    if not appConfig.get("late_chunking_enabled", False):
        return NoOpLateChunker()
    # Future: return a real implementation when a long-context model is configured
    logger.warning(
        "late_chunking_enabled_but_no_implementation_available",
    )
    return NoOpLateChunker()
