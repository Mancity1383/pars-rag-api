from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks

from src.routes import projectFilesRoutes

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_ingestion_dispatch_returns_celery_task_id(monkeypatch):
    monkeypatch.setattr(
        projectFilesRoutes.perform_rag_ingestion_task,
        "delay",
        lambda document_id: SimpleNamespace(id=f"celery-{document_id}"),
    )
    background_tasks = BackgroundTasks()

    task_id = projectFilesRoutes.dispatch_ingestion_task(
        background_tasks,
        "document-123",
    )

    assert task_id == "celery-document-123"
    assert background_tasks.tasks == []


def test_ingestion_dispatch_falls_back_when_redis_is_unavailable(monkeypatch):
    def unavailable(_document_id):
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(
        projectFilesRoutes.perform_rag_ingestion_task,
        "delay",
        unavailable,
    )
    background_tasks = BackgroundTasks()

    task_id = projectFilesRoutes.dispatch_ingestion_task(
        background_tasks,
        "12345678-abcd",
    )

    assert task_id == "task_inline_12345678"
    assert len(background_tasks.tasks) == 1
    task = background_tasks.tasks[0]
    assert task.func is projectFilesRoutes.perform_rag_ingestion_task
    assert task.args == ("12345678-abcd",)
