from __future__ import annotations

import threading

import pytest

from src.services.llm import TookaLocalEmbeddings, appConfig

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _Vector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class _OomUntilBatchEightModel:
    def __init__(self):
        self.batch_sizes = []

    def encode(self, texts, *, batch_size, **_kwargs):
        self.batch_sizes.append(batch_size)
        if batch_size > 8:
            raise RuntimeError("CUDA out of memory")
        return [_Vector([float(index), 1.0]) for index, _text in enumerate(texts)]


def test_cuda_oom_reduces_embedding_batch_without_switching_to_cpu(monkeypatch):
    embeddings = object.__new__(TookaLocalEmbeddings)
    embeddings.model = _OomUntilBatchEightModel()
    embeddings.device = "cuda"
    embeddings._encode_lock = threading.Lock()
    embeddings._effective_embedding_batch_size = 32
    embeddings._switch_to_cpu_after_cuda_failure = lambda _exc: pytest.fail(
        "A recoverable batch-size OOM must not switch the model to CPU"
    )
    monkeypatch.setitem(appConfig, "embedding_batch_size", 32)
    monkeypatch.setattr(
        TookaLocalEmbeddings,
        "_clear_cuda_cache",
        staticmethod(lambda: None),
    )

    result = embeddings.embed_documents(["الف", "ب", "پ"])

    assert embeddings.model.batch_sizes == [32, 16, 8]
    assert embeddings._effective_embedding_batch_size == 8
    assert embeddings.device == "cuda"
    assert len(result) == 3

