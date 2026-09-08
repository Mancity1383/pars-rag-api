import uuid
from types import SimpleNamespace

import pytest

from src.rag.ingestion import chunk_persistence

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _Query:
    def __init__(self, client, table_name):
        self.client = client
        self.table_name = table_name
        self.payload = None
        self.ids = []

    def select(self, _columns):
        self.action = "select"
        return self

    def eq(self, _column, _value):
        return self

    def is_(self, _column, _value):
        return self

    def upsert(self, payload, on_conflict=None):
        assert on_conflict == "id"
        self.action = "upsert"
        self.payload = payload
        return self

    def delete(self):
        self.action = "delete"
        return self

    def in_(self, _column, ids):
        self.ids = list(ids)
        return self

    def execute(self):
        if self.action == "select":
            if self.table_name == "project_documents":
                return SimpleNamespace(data=[{"active_generation_id": "old_gen"}])
            return SimpleNamespace(data=[{"id": "old-1"}])
        if self.action == "rpc":
            return SimpleNamespace(
                data=[
                    {
                        "activated": True,
                        "current_active_generation_id": self.client.rpc_payloads[-1][
                            "p_new_generation_id"
                        ],
                    }
                ]
            )
        if self.action == "upsert":
            self.client.upsert_calls += 1
            if self.client.fail_upsert:
                raise RuntimeError("write failed")
            self.client.rows.extend(self.payload)
            return SimpleNamespace(data=self.payload)
        if self.action == "delete":
            if not self.ids and self.table_name == "document_chunks":
                self.client.deleted.append("old-1")
            else:
                self.client.deleted.extend(self.ids)
            return SimpleNamespace(data=[])
        raise AssertionError(self.action)


class _OracleDatabase:
    def __init__(self, *, fail_upsert=False):
        self.fail_upsert = fail_upsert
        self.upsert_calls = 0
        self.rows = []
        self.deleted = []
        self.rpc_payloads = []

    def table(self, name):
        assert name in {"document_chunks", "project_documents"}
        return _Query(self, name)

    def rpc(self, name, payload):
        assert name == "activate_context_groups_and_generation"
        self.rpc_payloads.append(payload)
        q = _Query(self, "rpc")
        q.action = "rpc"
        return q


def test_replacement_retires_old_chunks_only_after_complete_insert(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()

    ids = chunk_persistence._store_replacement_chunks(
        oracle_client=client,
        document_id="doc-1",
        generation_id="gen-test-1",
        processed_chunks=[{"content": "one"}, {"content": "two"}],
        embeddings=[[0.1], [0.2]],
        embedding_model=object(),
        update_status=lambda *_args: None,
        insert_batch_size=1,
    )

    assert len(ids) == 2
    assert client.deleted == ["old-1"]
    assert {row["id"] for row in client.rows} == set(ids)


def test_partial_replacement_is_compensated_without_deleting_old_chunks(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase(fail_upsert=True)

    with pytest.raises(RuntimeError, match="write failed"):
        chunk_persistence._store_replacement_chunks(
            oracle_client=client,
            document_id="doc-1",
            generation_id="gen-test-1",
            processed_chunks=[{"content": "one"}],
            embeddings=[[0.1]],
            embedding_model=object(),
            update_status=lambda *_args: None,
            insert_batch_size=1,
        )

    assert client.upsert_calls == 3
    assert "old-1" not in client.deleted
    assert len(client.deleted) == 1


def test_context_group_ids_match_persisted_chunk_ids(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()
    document_id = str(uuid.uuid4())
    generation_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    group_id = str(uuid.uuid4())

    stored_ids = chunk_persistence._store_replacement_chunks(
        oracle_client=client,
        document_id=document_id,
        generation_id=generation_id,
        processed_chunks=[{"id": chunk_id, "content": "linked chunk"}],
        embeddings=[[0.1]],
        embedding_model=object(),
        update_status=lambda *_args: None,
        context_groups=[
            {
                "id": group_id,
                "document_id": document_id,
                "generation_id": generation_id,
            }
        ],
        context_group_members=[
            {
                "context_group_id": group_id,
                "chunk_id": chunk_id,
                "role": "anchor",
                "relation_reason": "MULTIMODAL_ANCHOR",
                "relation_score": 1.0,
            }
        ],
    )

    assert stored_ids == [chunk_id]
    assert client.rpc_payloads[0]["p_context_group_members"][0]["chunk_id"] == chunk_id


def test_dangling_context_member_is_rejected_before_storage():
    client = _OracleDatabase()
    document_id = str(uuid.uuid4())
    generation_id = str(uuid.uuid4())
    group_id = str(uuid.uuid4())

    with pytest.raises(ValueError, match="missing chunk_id"):
        chunk_persistence._store_replacement_chunks(
            oracle_client=client,
            document_id=document_id,
            generation_id=generation_id,
            processed_chunks=[{"id": str(uuid.uuid4()), "content": "chunk"}],
            embeddings=[[0.1]],
            embedding_model=object(),
            update_status=lambda *_args: None,
            context_groups=[
                {
                    "id": group_id,
                    "document_id": document_id,
                    "generation_id": generation_id,
                }
            ],
            context_group_members=[
                {
                    "context_group_id": group_id,
                    "chunk_id": str(uuid.uuid4()),
                    "role": "anchor",
                }
            ],
        )

    assert client.upsert_calls == 0


def test_parent_rows_are_non_searchable_and_children_keep_valid_links(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()
    document_id = str(uuid.uuid4())
    generation_id = str(uuid.uuid4())
    child_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    parent_id = str(uuid.uuid4())

    class Embeddings:
        device = "cpu"

        def __init__(self):
            self.inputs = []

        def embed_documents(self, texts):
            self.inputs.extend(texts)
            return [[float(index), 1.0] for index, _text in enumerate(texts)]

    model = Embeddings()
    chunks = [
        {
            "id": child_ids[0],
            "content": "first precise child",
            "_embedding_content": "first search text",
            "parent_chunk_id": parent_id,
            "original_content": {"text": "first precise child"},
        },
        {
            "id": child_ids[1],
            "content": "second precise child",
            "_embedding_content": "second search text",
            "parent_chunk_id": parent_id,
            "original_content": {"text": "second precise child"},
        },
        {
            "id": parent_id,
            "content": "first precise child\n\nsecond precise child",
            "_embedding_content": "must never be embedded",
            "original_content": {
                "is_parent_chunk": True,
                "child_chunk_ids": child_ids,
                "child_count": 2,
            },
        },
    ]

    stored_ids = chunk_persistence.vectorize_and_store_chunks(
        chunks,
        document_id,
        generation_id=generation_id,
        previous_generation_id=None,
        embedding_model=model,
        oracle_client=client,
        app_config={"embedding_batch_size": 8, "embedding_dimension": 2},
        update_status=lambda *_args: None,
    )

    assert stored_ids == [*child_ids, parent_id]
    assert model.inputs == ["first search text", "second search text"]
    rows = {row["id"]: row for row in client.rows}
    assert rows[parent_id]["embedding"] is None
    assert rows[parent_id]["lexical_content"] is None
    assert rows[parent_id]["generation_id"] == generation_id
    assert [rows[child_id]["parent_chunk_id"] for child_id in child_ids] == [
        parent_id,
        parent_id,
    ]
    assert all(rows[child_id]["embedding"] is not None for child_id in child_ids)
    assert all(rows[child_id]["lexical_content"] for child_id in child_ids)


def test_incomplete_embedding_batch_is_rejected_before_storage(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()

    class IncompleteEmbeddings:
        device = "cpu"

        def __init__(self):
            self.calls = 0

        def embed_documents(self, _texts):
            self.calls += 1
            return [[0.1, 0.2]]

    model = IncompleteEmbeddings()
    with pytest.raises(ValueError, match="cardinality mismatch"):
        chunk_persistence.vectorize_and_store_chunks(
            [{"content": "first"}, {"content": "second"}],
            str(uuid.uuid4()),
            generation_id=str(uuid.uuid4()),
            embedding_model=model,
            oracle_client=client,
            app_config={"embedding_batch_size": 8, "embedding_dimension": 2},
            update_status=lambda *_args: None,
        )

    assert client.upsert_calls == 0
    assert model.calls == 1


def test_non_sequence_embedding_is_rejected_without_retry(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()

    class InvalidEmbeddings:
        device = "cpu"

        def __init__(self):
            self.calls = 0

        def embed_documents(self, _texts):
            self.calls += 1
            return [None]

    model = InvalidEmbeddings()
    with pytest.raises(ValueError, match="not a numeric sequence"):
        chunk_persistence.vectorize_and_store_chunks(
            [{"content": "searchable"}],
            str(uuid.uuid4()),
            generation_id=str(uuid.uuid4()),
            embedding_model=model,
            oracle_client=client,
            app_config={"embedding_batch_size": 8, "embedding_dimension": 2},
            update_status=lambda *_args: None,
        )

    assert client.upsert_calls == 0
    assert model.calls == 1


def test_zero_norm_embedding_is_rejected_before_storage(monkeypatch):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()

    class ZeroEmbeddings:
        device = "cpu"

        def embed_documents(self, _texts):
            return [[0.0, -0.0]]

    with pytest.raises(ValueError, match="positive norm"):
        chunk_persistence.vectorize_and_store_chunks(
            [{"content": "searchable"}],
            str(uuid.uuid4()),
            generation_id=str(uuid.uuid4()),
            embedding_model=ZeroEmbeddings(),
            oracle_client=client,
            app_config={"embedding_batch_size": 8, "embedding_dimension": 2},
            update_status=lambda *_args: None,
        )

    assert client.upsert_calls == 0


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_embeddings_are_rejected_before_storage(
    monkeypatch,
    invalid_value,
):
    monkeypatch.setattr(chunk_persistence.time, "sleep", lambda _seconds: None)
    client = _OracleDatabase()

    class InvalidEmbeddings:
        device = "cpu"

        def embed_documents(self, _texts):
            return [[0.1, invalid_value]]

    with pytest.raises(ValueError, match="non-finite"):
        chunk_persistence.vectorize_and_store_chunks(
            [{"content": "searchable"}],
            str(uuid.uuid4()),
            generation_id=str(uuid.uuid4()),
            embedding_model=InvalidEmbeddings(),
            oracle_client=client,
            app_config={"embedding_batch_size": 8, "embedding_dimension": 2},
            update_status=lambda *_args: None,
        )

    assert client.upsert_calls == 0


def test_parent_with_missing_or_single_child_is_rejected_before_storage():
    client = _OracleDatabase()
    parent_id = str(uuid.uuid4())
    child_id = str(uuid.uuid4())

    with pytest.raises(ValueError, match="at least two children"):
        chunk_persistence._store_replacement_chunks(
            oracle_client=client,
            document_id=str(uuid.uuid4()),
            generation_id=str(uuid.uuid4()),
            processed_chunks=[
                {
                    "id": child_id,
                    "content": "only child",
                    "parent_chunk_id": parent_id,
                },
                {
                    "id": parent_id,
                    "content": "only child",
                    "original_content": {
                        "is_parent_chunk": True,
                        "child_chunk_ids": [child_id],
                    },
                },
            ],
            embeddings=[[0.1], [0.2]],
            embedding_model=object(),
            update_status=lambda *_args: None,
        )

    assert client.upsert_calls == 0
