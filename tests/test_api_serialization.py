from src.utils.api_serialization import public_record, public_records


def test_public_record_removes_legacy_identity_and_storage_fields_recursively():
    row = {
        "id": "project-1",
        "clerk_id": "local-user",
        "s3_key": "projects/private/file.pdf",
        "agent_type": "legacy",
        "nested": {"edited_by": "local-user", "content": "safe"},
    }

    assert public_record(row) == {"id": "project-1", "nested": {"content": "safe"}}


def test_public_records_handles_empty_and_multiple_rows():
    assert public_records(None) == []
    assert public_records([{"id": "1", "clerk_id": "x"}, {"id": "2"}]) == [
        {"id": "1"},
        {"id": "2"},
    ]
