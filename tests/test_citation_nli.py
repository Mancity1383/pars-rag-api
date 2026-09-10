"""Safety contracts for the multilingual citation NLI adapter."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.rag.retrieval.citation_nli import CitationNLIScorer

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_label_indices_can_be_resolved_from_label2id():
    model = SimpleNamespace(
        config=SimpleNamespace(
            id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            label2id={"contradiction": 0, "neutral": 1, "entailment": 2},
        )
    )

    assert CitationNLIScorer._resolve_label_indices(model) == {
        "contradiction": 0,
        "neutral": 1,
        "entailment": 2,
    }


def test_ambiguous_generic_label_order_is_rejected():
    model = SimpleNamespace(
        config=SimpleNamespace(
            id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            label2id={"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2},
        )
    )

    with pytest.raises(ValueError, match="recognizable entailment labels"):
        CitationNLIScorer._resolve_label_indices(model)


def test_pair_scoring_uses_bounded_microbatches():
    batch_sizes = []

    class _Tensor:
        def to(self, _device):
            return self

    class _Probabilities(list):
        def cpu(self):
            return self

    class _Tokenizer:
        def __call__(self, premises, hypotheses, **_kwargs):
            assert len(premises) == len(hypotheses)
            assert _kwargs["truncation"] is False
            if not _kwargs.get("return_tensors"):
                return {"input_ids": [[1, 2, 3] for _ in premises]}
            batch_sizes.append(len(premises))
            return {"input_ids": _Tensor()}

    class _Model:
        def __call__(self, **encoded):
            assert "input_ids" in encoded
            size = batch_sizes[-1]
            return SimpleNamespace(
                logits=_Probabilities([[0.8, 0.15, 0.05] for _ in range(size)])
            )

    class _Torch:
        @staticmethod
        def inference_mode():
            return nullcontext()

        @staticmethod
        def softmax(logits, dim):
            assert dim == -1
            return logits

    scorer = CitationNLIScorer(model_name="fake", batch_size=2)
    scorer._tokenizer = _Tokenizer()
    scorer._model = _Model()
    scorer._torch = _Torch()
    scorer._label_indices = {"entailment": 0, "neutral": 1, "contradiction": 2}

    scores = scorer.score_pairs([("evidence", "claim")] * 5)

    assert batch_sizes == [2, 2, 1]
    assert scores is not None
    assert len(scores) == 5
    assert scores[0].entailment == 0.8


def test_long_pair_is_never_silently_truncated():
    class Tokenizer:
        def __call__(self, _premises, _hypotheses, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": [[1] * 65]}

    class Model:
        def __call__(self, **_encoded):
            pytest.fail("An incomplete claim must never reach inference")

    scorer = CitationNLIScorer(model_name="fake", max_length=64)
    scorer._tokenizer = Tokenizer()
    scorer._model = Model()
    scorer._torch = SimpleNamespace(inference_mode=nullcontext)
    scorer._label_indices = {"entailment": 0, "neutral": 1, "contradiction": 2}
    assert (
        scorer.score_pairs([("long premise", "claim with a contradictory tail")])
        is None
    )


@pytest.mark.parametrize("stage", ["load", "predict"])
def test_timeout_bounds_worker_count_and_recovers(monkeypatch, stage):
    import threading

    from src.rag.retrieval import citation_nli

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    scorer = CitationNLIScorer(model_name="fake")
    monkeypatch.setattr(citation_nli, "_SCORING_TIMEOUT_SECONDS", 0.02)

    def blocked(*_args):
        entered.set()
        try:
            release.wait(2)
            return False if stage == "load" else None
        finally:
            finished.set()

    monkeypatch.setattr(
        scorer, "_ensure_loaded" if stage == "load" else "_score_pairs", blocked
    )
    try:
        assert scorer.score_pairs([("evidence", "claim")]) is None
        assert entered.is_set()
        assert scorer._worker_lock.locked()
        for _ in range(10):
            assert scorer.score_pairs([("evidence", "claim")]) is None
    finally:
        release.set()
        assert finished.wait(1)
    # Wait for cleanup, without depending on thread scheduling after the event.
    assert scorer._worker_lock.acquire(timeout=1)
    scorer._worker_lock.release()
    monkeypatch.setattr(scorer, "_score_pairs", lambda pairs: [])
    assert scorer.score_pairs([("evidence", "claim")]) == []


def test_empty_model_name_is_unavailable_without_loading():
    assert CitationNLIScorer(model_name="").score_pairs([("evidence", "claim")]) is None
