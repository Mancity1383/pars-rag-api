import pytest

from src.config.index import appConfig, resolve_reranker_device
from src.rag.retrieval.reranker import MultilingualReranker


@pytest.mark.policy
def test_reranker_defaults_to_cpu_to_avoid_competing_with_embeddings():
    assert resolve_reranker_device(None) == "cpu"
    assert resolve_reranker_device("") == "cpu"
    assert resolve_reranker_device(" CUDA:0 ") == "cuda:0"
    assert appConfig["reranker_batch_size"] >= 1
    assert appConfig["reranker_isolate_process"] is True


@pytest.mark.unit
def test_missing_local_reranker_falls_back_without_breaking_retrieval(
    reset_reranker_model_cache,
):
    original_model = appConfig["reranker_model"]
    original_local_only = appConfig["reranker_local_files_only"]
    appConfig["reranker_model"] = "missing/local-reranker-model"
    appConfig["reranker_local_files_only"] = True
    chunks = [
        {"id": "first", "content": "اول"},
        {"id": "second", "content": "دوم"},
    ]
    try:
        reranked = MultilingualReranker().rerank("پرسش", chunks, top_n=1)
    finally:
        appConfig["reranker_model"] = original_model
        appConfig["reranker_local_files_only"] = original_local_only

    assert [chunk["id"] for chunk in reranked] == ["first"]
