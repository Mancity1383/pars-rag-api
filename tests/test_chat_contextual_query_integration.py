from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rag.retrieval.contextual_query import ContextualQueryResult
from src.routes import projectRoutes

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_no_context_response_matches_user_language():
    assert projectRoutes._no_context_response("این چیست؟").startswith("اطلاعاتی")
    assert projectRoutes._no_context_response("What is this?").startswith("No relevant")


def test_contextual_query_resolver_loads_history_only_when_enabled(monkeypatch):
    calls = {}

    def history(chat_id, exclude_message_id=None):
        calls["history"] = (chat_id, exclude_message_id)
        return [{"role": "user", "content": "موضوع اول چیست؟"}]

    def rewrite(query, history, **settings):
        calls["rewrite"] = (query, history, settings)
        return ContextualQueryResult(
            original_query=query,
            effective_query="موضوع اول چه محدودیتی دارد؟",
            applied=True,
            confidence=0.9,
            reason="resolved",
            history_message_count=1,
            duration_ms=12.0,
        )

    monkeypatch.setattr(projectRoutes, "get_chat_history", history)
    monkeypatch.setattr(projectRoutes, "rewrite_query_from_history", rewrite)
    monkeypatch.setattr(
        projectRoutes.metrics,
        "query_rewrite_finished",
        lambda outcome, duration: calls.setdefault("metric", (outcome, duration)),
    )

    result = projectRoutes._resolve_contextual_query(
        chat_id="chat-1",
        current_message_id="message-2",
        message_content="چه محدودیتی دارد؟",
        project_settings={
            "history_query_rewrite_enabled": True,
            "history_query_rewrite_max_messages": 8,
        },
    )

    assert result.applied is True
    assert calls["history"] == ("chat-1", "message-2")
    assert calls["rewrite"][2]["enabled"] is True
    assert calls["rewrite"][2]["max_messages"] == 8
    assert calls["metric"] == ("applied", 0.012)


def test_contextual_query_resolver_does_not_read_history_when_disabled(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        projectRoutes,
        "get_chat_history",
        lambda *args, **kwargs: pytest.fail("history must not be read"),
    )

    def rewrite(query, history, **settings):
        calls["history"] = history
        calls["settings"] = settings
        return SimpleNamespace(
            original_query=query,
            effective_query=query,
            applied=False,
            confidence=0.0,
            reason="feature_disabled",
            history_message_count=0,
            duration_ms=0.0,
        )

    monkeypatch.setattr(projectRoutes, "rewrite_query_from_history", rewrite)
    monkeypatch.setattr(
        projectRoutes.metrics,
        "query_rewrite_finished",
        lambda outcome, duration: calls.setdefault("metric", (outcome, duration)),
    )

    result = projectRoutes._resolve_contextual_query(
        chat_id="chat-1",
        current_message_id="message-2",
        message_content="سؤال مستقل",
        project_settings={"history_query_rewrite_enabled": False},
    )

    assert result.effective_query == "سؤال مستقل"
    assert calls["history"] == []
    assert calls["settings"]["enabled"] is False
    assert calls["metric"] == ("disabled", 0.0)


def test_grounded_generation_adapter_supplies_runtime_dependencies(monkeypatch):
    captured = {}

    def invoke(
        *,
        user_query,
        texts,
        images,
        tables,
        citations,
        llm_registry,
        config,
    ):
        captured.update(
            {
                "user_query": user_query,
                "texts": texts,
                "images": images,
                "tables": tables,
                "citations": citations,
                "llm_registry": llm_registry,
                "config": config,
            }
        )
        return "grounded answer", citations

    monkeypatch.setattr(
        projectRoutes,
        "prepare_prompt_and_invoke_llm_with_citations",
        invoke,
    )
    citations = [{"source_id": "S1"}]

    result = projectRoutes._invoke_grounded_generation(
        "پرسش",
        ["متن"],
        ["image"],
        ["table"],
        citations,
    )

    assert result == ("grounded answer", citations)
    assert captured["llm_registry"] is projectRoutes.openAI
    assert captured["config"] is projectRoutes.appConfig
    assert captured["user_query"] == "پرسش"
