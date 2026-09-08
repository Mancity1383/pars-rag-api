"""Schema lifecycle for the Oracle Text side of hybrid retrieval."""

from __future__ import annotations

from typing import Any

import oracledb

from src.config.logging import get_logger
from src.rag.retrieval.local_search import materialized_lexical_search_text
from src.services.oracle_db import get_connection, sanitize_db_value

logger = get_logger(__name__)

_TEXT_INDEX = "IDX_DC_LEXICAL_CTX"
_WORLD_LEXER = "RAG_WORLD_LEXER"


def _row_mapping(cursor, row) -> dict[str, Any]:
    columns = [description[0].lower() for description in cursor.description]
    return {
        column: sanitize_db_value(value)
        for column, value in zip(columns, row, strict=True)
    }


def ensure_oracle_text_schema(
    *, backfill: bool = True, rebuild_lexical_content: bool = False
) -> dict[str, Any]:
    """Create lexical storage/index and optionally populate existing chunk rows."""

    conn = get_connection()
    cursor = conn.cursor()
    column_created = False
    preference_created = False
    index_created = False
    backfilled_rows = 0
    lexer_name = "CTXSYS.DEFAULT_LEXER"
    try:
        cursor.execute(
            "SELECT COUNT(*) FROM user_tables WHERE table_name = 'DOCUMENT_CHUNKS'"
        )
        if int(cursor.fetchone()[0]) == 0:
            raise RuntimeError(
                "DOCUMENT_CHUNKS does not exist; run init_oracle_db.py first"
            )

        cursor.execute(
            "SELECT COUNT(*) FROM user_tab_columns "
            "WHERE table_name = 'DOCUMENT_CHUNKS' "
            "AND column_name = 'LEXICAL_CONTENT'"
        )
        if int(cursor.fetchone()[0]) == 0:
            cursor.execute(
                "ALTER TABLE document_chunks ADD (lexical_content CLOB)"
            )
            conn.commit()
            column_created = True

        if backfill:
            where_clause = "" if rebuild_lexical_content else "WHERE dc.lexical_content IS NULL"
            cursor.execute(
                f"SELECT dc.* FROM document_chunks dc {where_clause}"
            )
            rows = [_row_mapping(cursor, row) for row in cursor.fetchall()]
            updates = [
                {
                    "chunk_id": str(row["id"]),
                    "lexical_content": materialized_lexical_search_text(row),
                }
                for row in rows
            ]
            if updates:
                writer = conn.cursor()
                try:
                    writer.setinputsizes(lexical_content=oracledb.DB_TYPE_CLOB)
                    for start in range(0, len(updates), 100):
                        batch = updates[start : start + 100]
                        writer.executemany(
                            "UPDATE document_chunks "
                            "SET lexical_content = :lexical_content "
                            "WHERE id = :chunk_id",
                            batch,
                        )
                        conn.commit()
                        backfilled_rows += len(batch)
                finally:
                    writer.close()

        cursor.execute(
            "SELECT COUNT(*) FROM ctx_user_preferences WHERE pre_name = :name",
            {"name": _WORLD_LEXER},
        )
        if int(cursor.fetchone()[0]) == 0:
            try:
                cursor.execute(
                    "BEGIN CTXSYS.CTX_DDL.CREATE_PREFERENCE"
                    "(:name, 'WORLD_LEXER'); END;",
                    {"name": _WORLD_LEXER},
                )
                conn.commit()
                preference_created = True
                lexer_name = _WORLD_LEXER
            except oracledb.DatabaseError as preference_error:
                conn.rollback()
                if "PLS-00201" not in str(preference_error):
                    raise
                logger.warning(
                    "oracle_world_lexer_unavailable",
                    fallback=lexer_name,
                    recommendation=(
                        "Grant CTXAPP and EXECUTE ON CTXSYS.CTX_DDL to the "
                        "application schema to enable WORLD_LEXER"
                    ),
                )
        else:
            lexer_name = _WORLD_LEXER

        cursor.execute(
            "SELECT index_type, status FROM user_indexes "
            "WHERE index_name = :name",
            {"name": _TEXT_INDEX},
        )
        index = cursor.fetchone()
        valid_context_index = bool(
            index
            and str(index[0]).upper() == "DOMAIN"
            and str(index[1]).upper() == "VALID"
        )
        if not valid_context_index:
            if index:
                cursor.execute(f"DROP INDEX {_TEXT_INDEX} FORCE")
            cursor.execute(
                "CREATE INDEX idx_dc_lexical_ctx "
                "ON document_chunks (lexical_content) "
                "INDEXTYPE IS CTXSYS.CONTEXT "
                f"PARAMETERS ('LEXER {lexer_name} SYNC (ON COMMIT)')"
            )
            conn.commit()
            index_created = True

        result = {
            "column_created": column_created,
            "preference_created": preference_created,
            "index_created": index_created,
            "backfilled_rows": backfilled_rows,
            "lexer": lexer_name,
        }
        logger.info("oracle_text_schema_ready", **result)
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()
