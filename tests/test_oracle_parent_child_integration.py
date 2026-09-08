from __future__ import annotations

import json
import os
import uuid

import pytest

from src.services.oracle_db import get_connection, oracle

pytestmark = [pytest.mark.integration, pytest.mark.oracle]


@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_parent_child_and_neighbor_round_trip():
    document_id = str(uuid.uuid4())
    project_id = str(uuid.uuid4())
    generation_id = str(uuid.uuid4())
    parent_id = str(uuid.uuid4())
    child_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            "INSERT INTO project_documents "
            "(id, project_id, filename, clerk_id, active_generation_id) "
            "VALUES (:id, :project_id, :filename, :clerk_id, :generation_id)",
            {
                "id": document_id,
                "project_id": project_id,
                "filename": "parent-child-smoke.txt",
                "clerk_id": "parent-child-smoke",
                "generation_id": generation_id,
            },
        )
        cursor.execute(
            "INSERT INTO document_chunks "
            "(id, document_id, content, chunk_index, page_number, type, "
            "original_content, embedding, lexical_content, section_id, "
            "generation_id, is_enabled) VALUES "
            "(:id, :document_id, :content, 2, 1, :type, "
            ":original_content, NULL, NULL, :section_id, :generation_id, 1)",
            {
                "id": parent_id,
                "document_id": document_id,
                "content": "first child\n\nsecond child",
                "type": json.dumps(["text"]),
                "original_content": json.dumps(
                    {
                        "is_parent_chunk": True,
                        "child_chunk_ids": child_ids,
                        "child_count": 2,
                    }
                ),
                "section_id": "smoke-section",
                "generation_id": generation_id,
            },
        )
        for chunk_index, (child_id, content) in enumerate(
            zip(child_ids, ("first child", "second child"), strict=True)
        ):
            cursor.execute(
                "INSERT INTO document_chunks "
                "(id, document_id, content, chunk_index, page_number, type, "
                "original_content, parent_chunk_id, section_id, generation_id, "
                "is_enabled) VALUES "
                "(:id, :document_id, :content, :chunk_index, 1, :type, "
                ":original_content, :parent_id, :section_id, :generation_id, 1)",
                {
                    "id": child_id,
                    "document_id": document_id,
                    "content": content,
                    "chunk_index": chunk_index,
                    "type": json.dumps(["text"]),
                    "original_content": json.dumps({"text": content}),
                    "parent_id": parent_id,
                    "section_id": "smoke-section",
                    "generation_id": generation_id,
                },
            )
        connection.commit()

        parent_rows = oracle.rpc(
            "get_parent_chunks_for_children",
            {"p_chunk_ids": child_ids},
        ).execute().data
        assert len(parent_rows) == 2
        assert {row["id"] for row in parent_rows} == {parent_id}
        assert {row["_retrieved_child_id"] for row in parent_rows} == set(child_ids)
        assert all(row["embedding"] is None for row in parent_rows)

        neighbor_rows = oracle.rpc(
            "get_neighbor_chunks",
            {
                "p_document_id": document_id,
                "p_chunk_id": child_ids[0],
                "p_chunk_index": 0,
                "p_section_id": "smoke-section",
                "p_radius": 1,
            },
        ).execute().data
        assert [row["id"] for row in neighbor_rows] == [child_ids[1]]
    finally:
        try:
            cursor.execute(
                "DELETE FROM document_chunks WHERE document_id = :document_id",
                {"document_id": document_id},
            )
            cursor.execute(
                "DELETE FROM project_documents WHERE id = :document_id",
                {"document_id": document_id},
            )
            connection.commit()
        finally:
            cursor.close()
            connection.close()
