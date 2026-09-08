"""Oracle schema, VECTOR compatibility, and HNSW migration operations."""

import threading
from typing import Any, Dict, Optional

import oracledb

from src.config.index import appConfig
from src.config.logging import get_logger
from src.services.oracle_contracts import (
    DOCUMENT_CHUNKS_VECTOR_INDEX,
    ORACLE_VECTOR_FORMAT,
    SQL_IDENTIFIER_PATTERN,
    VECTOR_INFO_PATTERN,
)

logger = get_logger(__name__)

_POOL: Optional[oracledb.ConnectionPool] = None
_POOL_LOCK = threading.Lock()
_SPECIAL_COLUMN_CACHE: Dict[str, Dict[str, str]] = {}
_CACHE_LOCK = threading.Lock()

def _unconfigured_connection():
    raise RuntimeError("Oracle schema runtime is not configured")


get_connection = _unconfigured_connection


def _embedding_dimension() -> int:
    """Return the configured fixed vector dimension after validating Oracle limits."""

    dimension = int(appConfig.get("embedding_dimension", 1024))
    if not 1 <= dimension <= 65535:
        raise ValueError(
            "EMBEDDING_DIMENSION must be between 1 and 65535 for Oracle VECTOR"
        )
    return dimension


def _oracle_vector_target_accuracy() -> int:
    return max(1, min(100, int(appConfig.get("oracle_vector_target_accuracy", 95))))


def _document_chunks_hnsw_ddl() -> str:
    """Return the single canonical HNSW DDL used by setup and migration."""

    return (
        f"CREATE VECTOR INDEX {DOCUMENT_CHUNKS_VECTOR_INDEX} "
        "ON document_chunks (embedding) "
        "ORGANIZATION INMEMORY NEIGHBOR GRAPH "
        "DISTANCE COSINE WITH TARGET ACCURACY "
        f"{_oracle_vector_target_accuracy()}"
    )


def _document_chunks_table_ddl() -> str:
    """Build the canonical DOCUMENT_CHUNKS DDL for fresh installations."""

    return f"""
        CREATE TABLE document_chunks (
            id VARCHAR2(36) PRIMARY KEY,
            document_id VARCHAR2(36) NOT NULL,
            content CLOB NOT NULL,
            chunk_index NUMBER NOT NULL,
            page_number NUMBER,
            char_count NUMBER,
            type CLOB,
            original_content CLOB,
            embedding VECTOR({_embedding_dimension()}, {ORACLE_VECTOR_FORMAT}),
            lexical_content CLOB,
            section_id VARCHAR2(255),
            section_path CLOB,
            parent_chunk_id VARCHAR2(36),
            generation_id VARCHAR2(36),
            is_enabled NUMBER(1) DEFAULT 1,
            revision NUMBER DEFAULT 1,
            edited_at TIMESTAMP,
            edited_by VARCHAR2(255),
            auto_metadata CLOB,
            generated_questions CLOB,
            generated_keywords CLOB,
            toc_path CLOB,
            toc_depth NUMBER DEFAULT 0,
            toc_parent_path CLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT ck_document_chunk_revision CHECK (revision >= 1)
        )
        """


def _is_compatible_vector_column(column: Any, dimension: int) -> bool:
    """Check Oracle's release-compatible USER_TAB_COLUMNS.VECTOR_INFO value."""

    if not column or str(column[0]).upper() != "VECTOR":
        return False
    match = VECTOR_INFO_PATTERN.fullmatch(str(column[1] or "").strip())
    if not match or match.group(1) == "*":
        return False
    return (
        int(match.group(1)) == dimension
        and match.group(2).upper() == ORACLE_VECTOR_FORMAT
    )


def _validated_identifier(value: str, *, field: str) -> str:
    normalized = str(value or "").strip().lower()
    if not SQL_IDENTIFIER_PATTERN.fullmatch(normalized):
        raise ValueError(f"Invalid Oracle {field}: {value!r}")
    return normalized


def _validated_select_columns(columns: str) -> str:
    if str(columns).strip() == "*":
        return "*"
    normalized = [
        _validated_identifier(column, field="select column")
        for column in str(columns).split(",")
        if column.strip()
    ]
    if not normalized:
        raise ValueError("At least one select column is required")
    return ", ".join(normalized)


def inspect_document_chunks_vector_schema() -> Dict[str, Any]:
    """Read-only health report for the vector column and HNSW index."""

    dimension = _embedding_dimension()
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT COUNT(*) FROM user_tables WHERE table_name = 'DOCUMENT_CHUNKS'"
        )
        table_exists = bool(int(cursor.fetchone()[0]))
        if not table_exists:
            return {
                "table_exists": False,
                "vector_column_compatible": False,
                "hnsw_ready": False,
                "configured_backend": appConfig.get("retrieval_vector_backend"),
            }

        cursor.execute(
            "SELECT data_type, vector_info FROM user_tab_columns "
            "WHERE table_name = 'DOCUMENT_CHUNKS' AND column_name = 'EMBEDDING'"
        )
        column = cursor.fetchone()
        cursor.execute(
            "SELECT index_type, index_subtype, status FROM user_indexes "
            "WHERE index_name = :index_name",
            {"index_name": DOCUMENT_CHUNKS_VECTOR_INDEX},
        )
        index = cursor.fetchone()
        hnsw_ready = bool(
            index
            and str(index[0]).upper() == "VECTOR"
            and str(index[1]).upper() == "INMEMORY_NEIGHBOR_GRAPH_HNSW"
            and str(index[2]).upper() == "VALID"
        )
        return {
            "table_exists": True,
            "dimension": dimension,
            "format": ORACLE_VECTOR_FORMAT,
            "vector_column": list(column) if column else None,
            "vector_column_compatible": _is_compatible_vector_column(
                column, dimension
            ),
            "hnsw_index": list(index) if index else None,
            "hnsw_ready": hnsw_ready,
            "target_accuracy": _oracle_vector_target_accuracy(),
            "configured_backend": appConfig.get("retrieval_vector_backend"),
        }
    finally:
        cursor.close()
        conn.close()


def reset_document_chunks_vector_schema(
    *, create_hnsw: Optional[bool] = None
) -> Dict[str, Any]:
    """Destructively align the embedding column and HNSW index with app config.

    This migration intentionally discards existing embedding values when the column is
    absent, is not an Oracle VECTOR, or has a different dimension/storage format. Chunk
    content and metadata are preserved. Call it explicitly; normal application startup
    must never discard embeddings implicitly.
    """

    dimension = _embedding_dimension()
    should_create_hnsw = (
        appConfig.get("retrieval_vector_backend") == "oracle_hnsw"
        if create_hnsw is None
        else bool(create_hnsw)
    )
    conn = get_connection()
    cursor = conn.cursor()
    column_reset = False
    index_created = False
    index_status = "not_requested"
    try:
        cursor.execute(
            "SELECT COUNT(*) FROM user_tables WHERE table_name = 'DOCUMENT_CHUNKS'"
        )
        if int(cursor.fetchone()[0]) == 0:
            raise RuntimeError(
                "DOCUMENT_CHUNKS does not exist; run init_oracle_db.py first"
            )

        cursor.execute(
            "SELECT data_type, vector_info FROM user_tab_columns "
            "WHERE table_name = 'DOCUMENT_CHUNKS' AND column_name = 'EMBEDDING'"
        )
        column = cursor.fetchone()
        compatible = _is_compatible_vector_column(column, dimension)

        if not compatible:
            cursor.execute(
                "SELECT index_name FROM user_indexes " "WHERE index_name = :index_name",
                {"index_name": DOCUMENT_CHUNKS_VECTOR_INDEX},
            )
            if cursor.fetchone():
                cursor.execute(f"DROP INDEX {DOCUMENT_CHUNKS_VECTOR_INDEX}")

            if column:
                cursor.execute(
                    "ALTER TABLE document_chunks DROP COLUMN embedding "
                    "CASCADE CONSTRAINTS"
                )
            cursor.execute(
                "ALTER TABLE document_chunks ADD "
                f"(embedding VECTOR({dimension}, {ORACLE_VECTOR_FORMAT}))"
            )
            conn.commit()
            column_reset = True
            with _CACHE_LOCK:
                _SPECIAL_COLUMN_CACHE.pop("DOCUMENT_CHUNKS", None)

        if should_create_hnsw:
            cursor.execute(
                "SELECT index_type, index_subtype, status FROM user_indexes "
                "WHERE index_name = :index_name",
                {"index_name": DOCUMENT_CHUNKS_VECTOR_INDEX},
            )
            index = cursor.fetchone()
            valid_hnsw = bool(
                index
                and str(index[0]).upper() == "VECTOR"
                and str(index[1]).upper() == "INMEMORY_NEIGHBOR_GRAPH_HNSW"
                and str(index[2]).upper() == "VALID"
            )
            index_status = "valid" if valid_hnsw else "missing"
            if not valid_hnsw:
                if index:
                    cursor.execute(f"DROP INDEX {DOCUMENT_CHUNKS_VECTOR_INDEX}")
                try:
                    cursor.execute(_document_chunks_hnsw_ddl())
                    conn.commit()
                    index_created = True
                    index_status = "created"
                except oracledb.DatabaseError as index_error:
                    conn.rollback()
                    if "ORA-51962" not in str(index_error):
                        raise
                    index_status = "skipped_insufficient_vector_memory"
                    logger.warning(
                        "oracle_hnsw_index_skipped",
                        reason="insufficient_vector_memory",
                        recommendation=(
                            "Configure Oracle VECTOR_MEMORY_SIZE, then rerun "
                            "scripts/reset_oracle_vector_schema.py --create-hnsw"
                        ),
                    )

        result = {
            "dimension": dimension,
            "format": ORACLE_VECTOR_FORMAT,
            "column_reset": column_reset,
            "index_created": index_created,
            "index_status": index_status,
        }
        logger.info("oracle_vector_schema_ready", **result)
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def init_tables():
    """Ensure all required tables exist in Oracle DB."""
    tables_sql = [
        """
        CREATE TABLE users (
            id VARCHAR2(36) PRIMARY KEY,
            clerk_id VARCHAR2(255) NOT NULL UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE projects (
            id VARCHAR2(36) PRIMARY KEY,
            name VARCHAR2(255) NOT NULL,
            description CLOB,
            clerk_id VARCHAR2(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE project_settings (
            id VARCHAR2(36) PRIMARY KEY,
            project_id VARCHAR2(36) NOT NULL UNIQUE,
            embedding_model VARCHAR2(255),
            rag_strategy VARCHAR2(255),
            chunks_per_search NUMBER,
            final_context_size NUMBER,
            similarity_threshold NUMBER,
            number_of_queries NUMBER,
            reranking_enabled NUMBER(1),
            reranking_model VARCHAR2(255),
            vector_weight NUMBER,
            keyword_weight NUMBER,
            metadata_filters CLOB,
            cross_language_enabled NUMBER(1) DEFAULT 0,
            cross_language_targets CLOB,
            source_priority_enabled NUMBER(1) DEFAULT 1,
            auto_enrichment_enabled NUMBER(1) DEFAULT 0,
            auto_question_count NUMBER DEFAULT 3,
            auto_keyword_count NUMBER DEFAULT 12,
            toc_hierarchy_enabled NUMBER(1) DEFAULT 1,
            history_query_rewrite_enabled NUMBER(1) DEFAULT 0,
            history_query_rewrite_max_messages NUMBER DEFAULT 6,
            image_ocr_mode VARCHAR2(32) DEFAULT 'auto',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE project_documents (
            id VARCHAR2(36) PRIMARY KEY,
            project_id VARCHAR2(36) NOT NULL,
            filename VARCHAR2(255) NOT NULL,
            s3_key VARCHAR2(255),
            file_size NUMBER,
            file_type VARCHAR2(100),
            processing_status VARCHAR2(100) DEFAULT 'pending',
            task_id VARCHAR2(255),
            source_type VARCHAR2(50) DEFAULT 'file',
            source_url CLOB,
            processing_details CLOB,
            clerk_id VARCHAR2(255) NOT NULL,
            active_generation_id VARCHAR2(36),
            ingestion_run_id VARCHAR2(36),
            auto_metadata CLOB,
            source_priority NUMBER DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT ck_project_doc_source_priority
                CHECK (source_priority BETWEEN -1 AND 1)
        )
        """,
        _document_chunks_table_ddl(),
        """
        CREATE TABLE spreadsheet_rows (
            id VARCHAR2(36) PRIMARY KEY,
            batch_id VARCHAR2(36) NOT NULL,
            project_id VARCHAR2(36) NOT NULL,
            document_id VARCHAR2(36) NOT NULL,
            sheet_index NUMBER NOT NULL,
            sheet_name VARCHAR2(512) NOT NULL,
            table_id VARCHAR2(512),
            row_number NUMBER NOT NULL,
            row_data CLOB NOT NULL,
            search_text CLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE spreadsheet_cells (
            id VARCHAR2(36) PRIMARY KEY,
            batch_id VARCHAR2(36) NOT NULL,
            project_id VARCHAR2(36) NOT NULL,
            document_id VARCHAR2(36) NOT NULL,
            row_id VARCHAR2(36) NOT NULL,
            sheet_index NUMBER NOT NULL,
            sheet_name VARCHAR2(512) NOT NULL,
            row_number NUMBER NOT NULL,
            column_index NUMBER NOT NULL,
            column_name VARCHAR2(1000) NOT NULL,
            normalized_column_name VARCHAR2(1000) NOT NULL,
            raw_value_text CLOB,
            value_text CLOB,
            normalized_value VARCHAR2(2000),
            value_number NUMBER,
            value_date TIMESTAMP,
            value_type VARCHAR2(20) NOT NULL,
            number_format VARCHAR2(255),
            is_percentage NUMBER(1) DEFAULT 0 NOT NULL,
            format_metadata VARCHAR2(2000),
            cell_reference VARCHAR2(64),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE chats (
            id VARCHAR2(36) PRIMARY KEY,
            title VARCHAR2(255) NOT NULL,
            project_id VARCHAR2(36) NOT NULL,
            clerk_id VARCHAR2(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE messages (
            id VARCHAR2(36) PRIMARY KEY,
            content CLOB NOT NULL,
            role VARCHAR2(50) DEFAULT 'user',
            chat_id VARCHAR2(36) NOT NULL,
            clerk_id VARCHAR2(255) NOT NULL,
            citations CLOB,
            trace_id VARCHAR2(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE context_groups (
            id VARCHAR2(36) PRIMARY KEY,
            document_id VARCHAR2(36) NOT NULL,
            generation_id VARCHAR2(36),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE context_group_members (
            context_group_id VARCHAR2(36) NOT NULL,
            chunk_id VARCHAR2(36) NOT NULL,
            role VARCHAR2(50),
            relation_reason VARCHAR2(255),
            relation_score NUMBER,
            PRIMARY KEY (context_group_id, chunk_id)
        )
        """,
        """
        CREATE TABLE document_chunk_revisions (
            id VARCHAR2(36) PRIMARY KEY,
            chunk_id VARCHAR2(36) NOT NULL,
            document_id VARCHAR2(36) NOT NULL,
            revision NUMBER NOT NULL,
            content CLOB NOT NULL,
            auto_metadata CLOB,
            is_enabled NUMBER(1) DEFAULT 1,
            edited_by VARCHAR2(255),
            reason CLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_chunk_revision UNIQUE (chunk_id, revision)
        )
        """,
    ]

    conn = get_connection()
    try:
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT table_name FROM user_tables")
            existing_tables = set(row[0].lower() for row in cursor.fetchall())

            for sql in tables_sql:
                table_name = sql.split("CREATE TABLE")[1].strip().split()[0].lower()
                if table_name not in existing_tables:
                    try:
                        cursor.execute(sql)
                        conn.commit()
                        existing_tables.add(table_name)
                        logger.info(f"Created table {table_name} in Oracle DB")
                    except Exception as e:
                        logger.warning(f"Could not create table {table_name}: {str(e)}")

            if "project_settings" in existing_tables:
                try:
                    cursor.execute(
                        "SELECT column_name FROM user_tab_columns WHERE table_name = 'PROJECT_SETTINGS'"
                    )
                    settings_cols = set(row[0].lower() for row in cursor.fetchall())
                    settings_features = {
                        "metadata_filters": "metadata_filters CLOB",
                        "cross_language_enabled": "cross_language_enabled NUMBER(1) DEFAULT 0",
                        "cross_language_targets": "cross_language_targets CLOB",
                        "source_priority_enabled": "source_priority_enabled NUMBER(1) DEFAULT 1",
                        "auto_enrichment_enabled": "auto_enrichment_enabled NUMBER(1) DEFAULT 0",
                        "auto_question_count": "auto_question_count NUMBER DEFAULT 3",
                        "auto_keyword_count": "auto_keyword_count NUMBER DEFAULT 12",
                        "toc_hierarchy_enabled": "toc_hierarchy_enabled NUMBER(1) DEFAULT 1",
                        "history_query_rewrite_enabled": "history_query_rewrite_enabled NUMBER(1) DEFAULT 0",
                        "history_query_rewrite_max_messages": "history_query_rewrite_max_messages NUMBER DEFAULT 6",
                        "image_ocr_mode": "image_ocr_mode VARCHAR2(32) DEFAULT 'auto'",
                    }
                    missing = [
                        definition
                        for name, definition in settings_features.items()
                        if name not in settings_cols
                    ]
                    if missing:
                        cursor.execute(
                            f"ALTER TABLE project_settings ADD ({', '.join(missing)})"
                        )
                        conn.commit()
                except Exception as e:
                    logger.warning(f"Could not alter project_settings table: {str(e)}")

            if "project_documents" in existing_tables:
                try:
                    cursor.execute(
                        "SELECT column_name FROM user_tab_columns WHERE table_name = 'PROJECT_DOCUMENTS'"
                    )
                    doc_cols = set(row[0].lower() for row in cursor.fetchall())
                    alter_cols = []
                    if "active_generation_id" not in doc_cols:
                        alter_cols.append("active_generation_id VARCHAR2(36)")
                    if "ingestion_run_id" not in doc_cols:
                        alter_cols.append("ingestion_run_id VARCHAR2(36)")
                    if "updated_at" not in doc_cols:
                        alter_cols.append(
                            "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
                        )
                    if "auto_metadata" not in doc_cols:
                        alter_cols.append("auto_metadata CLOB")
                    if "source_priority" not in doc_cols:
                        alter_cols.append("source_priority NUMBER DEFAULT 0")
                    if alter_cols:
                        cursor.execute(
                            f"ALTER TABLE project_documents ADD ({', '.join(alter_cols)})"
                        )
                        conn.commit()
                        logger.info(
                            "Added missing ingestion lifecycle columns to project_documents"
                        )
                except Exception as e:
                    logger.warning(f"Could not alter project_documents table: {str(e)}")

            if "document_chunks" in existing_tables:
                try:
                    cursor.execute(
                        "SELECT column_name FROM user_tab_columns WHERE table_name = 'DOCUMENT_CHUNKS'"
                    )
                    chunk_cols = set(row[0].lower() for row in cursor.fetchall())
                    alter_cols = []
                    if "section_id" not in chunk_cols:
                        alter_cols.append("section_id VARCHAR2(255)")
                    if "section_path" not in chunk_cols:
                        alter_cols.append("section_path CLOB")
                    if "parent_chunk_id" not in chunk_cols:
                        alter_cols.append("parent_chunk_id VARCHAR2(36)")
                    if "generation_id" not in chunk_cols:
                        alter_cols.append("generation_id VARCHAR2(36)")
                    feature_columns = {
                        "is_enabled": "is_enabled NUMBER(1) DEFAULT 1",
                        "revision": "revision NUMBER DEFAULT 1",
                        "edited_at": "edited_at TIMESTAMP",
                        "edited_by": "edited_by VARCHAR2(255)",
                        "auto_metadata": "auto_metadata CLOB",
                        "generated_questions": "generated_questions CLOB",
                        "generated_keywords": "generated_keywords CLOB",
                        "toc_path": "toc_path CLOB",
                        "toc_depth": "toc_depth NUMBER DEFAULT 0",
                        "toc_parent_path": "toc_parent_path CLOB",
                        "lexical_content": "lexical_content CLOB",
                    }
                    alter_cols.extend(
                        definition
                        for name, definition in feature_columns.items()
                        if name not in chunk_cols
                    )
                    if alter_cols:
                        cursor.execute(
                            f"ALTER TABLE document_chunks ADD ({', '.join(alter_cols)})"
                        )
                        conn.commit()
                        logger.info(
                            "Added missing section/parent/generation columns to document_chunks table in Oracle DB"
                        )
                except Exception as e:
                    logger.warning(
                        f"Could not alter document_chunks table in Oracle DB: {str(e)}"
                    )

            try:
                cursor.execute("SELECT constraint_name FROM user_constraints")
                existing_constraints = {
                    str(row[0]).upper() for row in cursor.fetchall()
                }
                constraint_definitions = {
                    "CK_PROJECT_DOC_SOURCE_PRIORITY": (
                        "project_documents",
                        "ALTER TABLE project_documents ADD CONSTRAINT "
                        "ck_project_doc_source_priority "
                        "CHECK (source_priority BETWEEN -1 AND 1)",
                    ),
                    "CK_DOCUMENT_CHUNK_REVISION": (
                        "document_chunks",
                        "ALTER TABLE document_chunks ADD CONSTRAINT "
                        "ck_document_chunk_revision CHECK (revision >= 1)",
                    ),
                    "UQ_CHUNK_REVISION": (
                        "document_chunk_revisions",
                        "ALTER TABLE document_chunk_revisions ADD CONSTRAINT "
                        "uq_chunk_revision UNIQUE (chunk_id, revision)",
                    ),
                }
                for constraint_name, (
                    table_name,
                    statement,
                ) in constraint_definitions.items():
                    if (
                        table_name in existing_tables
                        and constraint_name not in existing_constraints
                    ):
                        try:
                            cursor.execute(statement)
                            conn.commit()
                            existing_constraints.add(constraint_name)
                            logger.info(
                                "Created Oracle data-integrity constraint",
                                constraint_name=constraint_name,
                            )
                        except Exception as constraint_error:
                            conn.rollback()
                            logger.warning(
                                "Could not create Oracle data-integrity constraint",
                                constraint_name=constraint_name,
                                error=str(constraint_error),
                            )
            except Exception as e:
                logger.warning(
                    "Could not inspect Oracle data-integrity constraints: " f"{str(e)}"
                )

            try:
                cursor.execute("SELECT index_name FROM user_indexes")
                existing_indexes = {str(row[0]).upper() for row in cursor.fetchall()}
                index_definitions = {
                    "IDX_DC_ACTIVE_NEIGHBOR": (
                        "document_chunks",
                        "CREATE INDEX idx_dc_active_neighbor ON document_chunks "
                        "(document_id, generation_id, section_id, chunk_index)",
                    ),
                    "IDX_DC_ENABLED_ACTIVE": (
                        "document_chunks",
                        "CREATE INDEX idx_dc_enabled_active ON document_chunks "
                        "(document_id, generation_id, is_enabled, chunk_index)",
                    ),
                    "IDX_DC_PARENT": (
                        "document_chunks",
                        "CREATE INDEX idx_dc_parent ON document_chunks "
                        "(parent_chunk_id)",
                    ),
                    "IDX_DC_GENERATION_CHUNK_UNQ": (
                        "document_chunks",
                        "CREATE UNIQUE INDEX idx_dc_generation_chunk_unq "
                        "ON document_chunks ("
                        "CASE WHEN generation_id IS NOT NULL THEN document_id END, "
                        "CASE WHEN generation_id IS NOT NULL THEN generation_id END, "
                        "CASE WHEN generation_id IS NOT NULL THEN chunk_index END)",
                    ),
                    "IDX_CG_DOC_GEN": (
                        "context_groups",
                        "CREATE INDEX idx_cg_doc_gen ON context_groups "
                        "(document_id, generation_id)",
                    ),
                    "IDX_CGM_CHUNK": (
                        "context_group_members",
                        "CREATE INDEX idx_cgm_chunk ON context_group_members "
                        "(chunk_id)",
                    ),
                    "IDX_DCR_DOCUMENT": (
                        "document_chunk_revisions",
                        "CREATE INDEX idx_dcr_document ON document_chunk_revisions "
                        "(document_id, chunk_id, revision)",
                    ),
                }
                if appConfig.get("retrieval_vector_backend") == "oracle_hnsw":
                    index_definitions[DOCUMENT_CHUNKS_VECTOR_INDEX] = (
                        "document_chunks",
                        _document_chunks_hnsw_ddl(),
                    )
                for index_name, (table_name, statement) in index_definitions.items():
                    if (
                        table_name in existing_tables
                        and index_name not in existing_indexes
                    ):
                        try:
                            cursor.execute(statement)
                            conn.commit()
                            existing_indexes.add(index_name)
                            logger.info(
                                "Created Oracle application index",
                                index_name=index_name,
                            )
                        except Exception as index_error:
                            conn.rollback()
                            logger.warning(
                                "Could not create Oracle application index",
                                index_name=index_name,
                                error=str(index_error),
                            )
            except Exception as e:
                logger.warning(
                    "Could not create one or more Oracle application indexes: "
                    f"{str(e)}"
                )

        finally:
            cursor.close()
    except Exception as e:
        logger.error(f"Error during init_tables: {str(e)}")
    finally:
        conn.close()
