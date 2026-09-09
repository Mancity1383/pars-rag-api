from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks

from src.routes import projectFilesRoutes

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_ingestion_dispatch_returns_celery_task_id(monkeypatch):
    monkeypatch.setitem(
        projectFilesRoutes.appConfig,
        "ingestion_execution_mode",
        "celery",
    )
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
    monkeypatch.setitem(
        projectFilesRoutes.appConfig,
        "ingestion_execution_mode",
        "auto",
    )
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


def test_inline_ingestion_never_contacts_celery(monkeypatch):
    monkeypatch.setitem(
        projectFilesRoutes.appConfig,
        "ingestion_execution_mode",
        "inline",
    )

    def unexpected_delay(_document_id):
        raise AssertionError("inline mode must not contact Celery or Redis")

    monkeypatch.setattr(
        projectFilesRoutes.perform_rag_ingestion_task,
        "delay",
        unexpected_delay,
    )
    background_tasks = BackgroundTasks()

    task_id = projectFilesRoutes.dispatch_ingestion_task(
        background_tasks,
        "87654321-abcd",
    )

    assert task_id == "task_inline_87654321"
    assert len(background_tasks.tasks) == 1
    assert background_tasks.tasks[0].func is projectFilesRoutes.perform_rag_ingestion_task
