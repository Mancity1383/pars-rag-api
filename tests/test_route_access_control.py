from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.models.index import ChatCreate
from src.routes import chatRoutes
from src.routes.access_control import (
    require_owned_project,
    require_project_chat_access,
)


class _Query:
    def __init__(self, rows):
        self._rows = rows
        self._filters = {}

    def select(self, _columns):
        return self

    def eq(self, column, value):
        self._filters[column] = value
        return self

    def execute(self):
        matches = [
            row
            for row in self._rows
            if all(row.get(key) == value for key, value in self._filters.items())
        ]
        return SimpleNamespace(data=matches)


class _Database:
    def __init__(self, *, projects=(), chats=()):
        self._tables = {"projects": list(projects), "chats": list(chats)}

    def table(self, name):
        return _Query(self._tables.get(name, []))

    def delete_owned_chat(self, *, chat_id, owner_id):
        return next(
            (
                row
                for row in self._tables["chats"]
                if row.get("id") == chat_id and row.get("clerk_id") == owner_id
            ),
            None,
        )

    def create_owned_chat(self, *, project_id, owner_id, title):
        project = next(
            (
                row
                for row in self._tables["projects"]
                if row.get("id") == project_id
                and row.get("clerk_id") == owner_id
            ),
            None,
        )
        if project is None:
            return None
        return {
            "id": "new-chat",
            "project_id": project_id,
            "clerk_id": owner_id,
            "title": title,
        }


def test_project_chat_guard_requires_same_owner_and_project():
    database = _Database(
        projects=[{"id": "project-a", "clerk_id": "owner-a"}],
        chats=[
            {
                "id": "chat-a",
                "project_id": "project-a",
                "clerk_id": "owner-a",
            }
        ],
    )

    chat = require_project_chat_access(
        "project-a",
        "chat-a",
        "owner-a",
        database=database,
    )

    assert chat["id"] == "chat-a"


@pytest.mark.parametrize(
    ("project_id", "chat_id", "owner_id"),
    [
        ("project-a", "chat-a", "owner-b"),
        ("project-b", "chat-a", "owner-a"),
        ("project-a", "chat-b", "owner-a"),
    ],
)
def test_project_chat_guard_rejects_cross_tenant_or_mismatched_ids(
    project_id,
    chat_id,
    owner_id,
):
    database = _Database(
        projects=[{"id": "project-a", "clerk_id": "owner-a"}],
        chats=[
            {
                "id": "chat-a",
                "project_id": "project-a",
                "clerk_id": "owner-a",
            }
        ],
    )

    with pytest.raises(HTTPException) as exc_info:
        require_project_chat_access(
            project_id,
            chat_id,
            owner_id,
            database=database,
        )

    assert exc_info.value.status_code == 404


def test_owned_project_guard_does_not_accept_another_owners_project():
    database = _Database(
        projects=[{"id": "project-a", "clerk_id": "owner-a"}],
    )

    with pytest.raises(HTTPException):
        require_owned_project("project-a", "owner-b", database=database)


@pytest.mark.asyncio
async def test_secure_chat_delete_rejects_unknown_chat(monkeypatch):
    monkeypatch.setattr(chatRoutes, "oracle", _Database())

    with pytest.raises(HTTPException) as exc_info:
        await chatRoutes.delete_chat("victim-chat", "attacker")

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_secure_chat_facade_hides_internal_exception_details(monkeypatch):
    class _FailingDatabase(_Database):
        def create_owned_chat(self, **_kwargs):
            raise RuntimeError("password=secret")

    monkeypatch.setattr(chatRoutes, "oracle", _FailingDatabase())

    with pytest.raises(HTTPException) as exc_info:
        await chatRoutes.create_chat(
            ChatCreate(title="Safe chat", project_id="project-a"),
            "owner-a",
        )

    assert exc_info.value.status_code == 500
    assert "secret" not in str(exc_info.value.detail)
