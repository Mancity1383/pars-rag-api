from types import SimpleNamespace

import pytest

from src.services import local_identity, web_fetcher


class _OwnerQuery:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.inserted = None

    def select(self, *_args):
        return self

    def eq(self, *_args):
        return self

    def insert(self, values):
        self.inserted = values
        self.rows = [values]
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


def test_local_identity_never_reads_request_headers(monkeypatch):
    query = _OwnerQuery([{"clerk_id": "local-user"}])
    monkeypatch.setattr(local_identity, "oracle", SimpleNamespace(table=lambda _name: query))
    monkeypatch.setitem(local_identity.appConfig, "local_owner_id", "local-user")

    assert local_identity.get_current_owner_id() == "local-user"


def test_local_identity_initializes_missing_owner(monkeypatch):
    query = _OwnerQuery()
    monkeypatch.setattr(local_identity, "oracle", SimpleNamespace(table=lambda _name: query))
    monkeypatch.setitem(local_identity.appConfig, "local_owner_id", "local-user")

    assert local_identity.get_current_owner_id() == "local-user"
    assert query.inserted == {"clerk_id": "local-user"}


def test_web_fetcher_blocks_private_addresses(monkeypatch):
    monkeypatch.setattr(
        web_fetcher.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("127.0.0.1", 80))],
    )

    with pytest.raises(ValueError, match="Private"):
        web_fetcher._validate_public_url("http://example.test/internal")


def test_web_fetcher_accepts_public_http_addresses(monkeypatch):
    monkeypatch.setattr(
        web_fetcher.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("93.184.216.34", 443))],
    )

    web_fetcher._validate_public_url("https://example.com/page")
