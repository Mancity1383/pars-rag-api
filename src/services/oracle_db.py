import array
import datetime
import json
import threading
import uuid
from typing import Any, Dict, List, Optional

import oracledb

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.parent_child import combine_chunk_texts, json_mapping
from src.rag.retrieval.local_search import cosine_similarity as _cosine_similarity
from src.rag.retrieval.neighbor_selection import (
    is_meaningful_neighbor_chunk as _is_meaningful_neighbor_chunk,
)
from src.rag.retrieval.neighbor_selection import (
    select_logical_neighbors as select_logical_neighbors,
)
from src.services import oracle_schema as _oracle_schema
from src.services.oracle_contracts import ORACLE_LOB_TYPES

logger = get_logger(__name__)

_POOL: Optional[oracledb.ConnectionPool] = None
_POOL_LOCK = threading.Lock()
_SPECIAL_COLUMN_CACHE: Dict[str, Dict[str, str]] = {}
_CACHE_LOCK = threading.Lock()

def _sync_schema_runtime() -> None:
    _oracle_schema.appConfig = appConfig
    _oracle_schema.get_connection = get_connection
    _oracle_schema.logger = logger
    _oracle_schema._SPECIAL_COLUMN_CACHE = _SPECIAL_COLUMN_CACHE
    _oracle_schema._CACHE_LOCK = _CACHE_LOCK


def _embedding_dimension() -> int:
    _sync_schema_runtime()
    return _oracle_schema._embedding_dimension()


def _oracle_vector_target_accuracy() -> int:
    _sync_schema_runtime()
    return _oracle_schema._oracle_vector_target_accuracy()


def _document_chunks_hnsw_ddl() -> str:
    _sync_schema_runtime()
    return _oracle_schema._document_chunks_hnsw_ddl()


def _document_chunks_table_ddl() -> str:
    _sync_schema_runtime()
    return _oracle_schema._document_chunks_table_ddl()


def _is_compatible_vector_column(column: Any, dimension: int) -> bool:
    _sync_schema_runtime()
    return _oracle_schema._is_compatible_vector_column(column, dimension)


def _validated_identifier(value: str, *, field: str) -> str:
    return _oracle_schema._validated_identifier(value, field=field)


def _validated_select_columns(columns: str) -> str:
    return _oracle_schema._validated_select_columns(columns)


def inspect_document_chunks_vector_schema() -> Dict[str, Any]:
    _sync_schema_runtime()
    return _oracle_schema.inspect_document_chunks_vector_schema()


def reset_document_chunks_vector_schema(
    *, create_hnsw: Optional[bool] = None
) -> Dict[str, Any]:
    _sync_schema_runtime()
    return _oracle_schema.reset_document_chunks_vector_schema(create_hnsw=create_hnsw)


def init_tables() -> None:
    _sync_schema_runtime()
    _oracle_schema.init_tables()


def is_meaningful_neighbor_chunk(row: Dict[str, Any]) -> bool:
    """Compatibility facade for the shared backend-neutral neighbor policy."""

    return _is_meaningful_neighbor_chunk(row)


def get_pool() -> oracledb.ConnectionPool:
    """Initialize and return thread-safe Oracle connection pool."""
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                user = appConfig["oracle_user"]
                password = appConfig["oracle_password"]
                host = appConfig["oracle_host"]
                port = appConfig["oracle_port"]
                sid = appConfig.get("oracle_sid")
                service_name = appConfig.get("oracle_service_name")

                if service_name:
                    dsn = oracledb.makedsn(host, port, service_name=service_name)
                elif sid:
                    dsn = oracledb.makedsn(host, port, sid=sid)
                else:
                    dsn = f"{host}:{port}/ORCL"

                min_conn = int(appConfig.get("oracle_pool_min", 2))
                max_conn = int(appConfig.get("oracle_pool_max", 10))
                increment = int(appConfig.get("oracle_pool_inc", 1))

                _POOL = oracledb.create_pool(
                    user=user,
                    password=password,
                    dsn=dsn,
                    min=min_conn,
                    max=max_conn,
                    increment=increment,
                )
                logger.info(
                    f"Oracle DB Connection Pool initialized (min={min_conn}, max={max_conn})"
                )
    return _POOL


def get_connection():
    """Acquire an Oracle Database connection from the connection pool (with direct connection fallback)."""
    try:
        pool = get_pool()
        return pool.acquire()
    except Exception as e:
        logger.warning(
            f"Connection pool acquisition failed, using direct connection fallback: {e}"
        )
        user = appConfig["oracle_user"]
        password = appConfig["oracle_password"]
        host = appConfig["oracle_host"]
        port = appConfig["oracle_port"]
        sid = appConfig.get("oracle_sid")
        service_name = appConfig.get("oracle_service_name")

        if service_name:
            dsn = oracledb.makedsn(host, port, service_name=service_name)
        elif sid:
            dsn = oracledb.makedsn(host, port, sid=sid)
        else:
            dsn = f"{host}:{port}/ORCL"

        return oracledb.connect(user=user, password=password, dsn=dsn)


def _get_special_column_types(cursor, table_name: str) -> Dict[str, str]:
    """Return and cache columns that require type-aware Oracle binding."""
    cache_key = table_name.upper()
    with _CACHE_LOCK:
        if cache_key in _SPECIAL_COLUMN_CACHE:
            return _SPECIAL_COLUMN_CACHE[cache_key]

    cursor.execute(
        """
        SELECT column_name, data_type
        FROM user_tab_columns
        WHERE table_name = :table_name
          AND data_type IN ('BLOB', 'CLOB', 'NCLOB', 'VECTOR')
        """,
        {"table_name": cache_key},
    )
    result = {
        str(column_name).lower(): str(data_type).upper()
        for column_name, data_type in cursor.fetchall()
    }
    with _CACHE_LOCK:
        _SPECIAL_COLUMN_CACHE[cache_key] = result
    return result


def _serialize_bind_value(value: Any, column_type: Optional[str] = None) -> Any:
    # Nullable VECTOR columns are required for non-searchable parent chunks.
    # Bind SQL NULL directly before applying numeric-vector validation.
    if value is None:
        return None
    if column_type == "VECTOR":
        if isinstance(value, array.array):
            return value
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return array.array("f", (float(item) for item in value))
        raise TypeError(
            "Oracle VECTOR values must be a numeric list, tuple, array.array, "
            "or NumPy-compatible array"
        )
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return 1 if value else 0
    return value


def _set_lob_input_sizes(cursor, params: Dict[str, Any], lob_params: Dict[str, str]):
    """Prevent large strings from being inferred as LONG binds (ORA-24816)."""
    input_sizes = {
        param_name: ORACLE_LOB_TYPES[data_type]
        for param_name, data_type in lob_params.items()
        if param_name in params
    }
    if input_sizes:
        cursor.setinputsizes(**input_sizes)


def sanitize_db_value(val: Any) -> Any:
    """Ensure database values (LOBs, Oracle Vectors, datetimes, bytes, tuples) are standard JSON serializable Python types."""
    if val is None:
        return None
    if isinstance(val, oracledb.LOB) or hasattr(val, "read"):
        try:
            val = val.read()
        except Exception:
            pass
    if isinstance(val, (bytes, bytearray)):
        try:
            return val.decode("utf-8")
        except Exception:
            return str(val)
    if hasattr(val, "tolist"):
        return val.tolist()
    if hasattr(val, "to_list"):
        return val.to_list()
    if type(val).__name__ in ("Vector", "oracledb.Vector", "DbVector") or isinstance(
        val, tuple
    ):
        try:
            return list(val)
        except Exception:
            pass
    if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
        return val.isoformat()
    if hasattr(val, "isoformat"):
        try:
            return val.isoformat()
        except Exception:
            pass
    if isinstance(val, str) and (
        val.strip().startswith("{") or val.strip().startswith("[")
    ):
        try:
            parsed = json.loads(val)
            return sanitize_db_value(parsed)
        except Exception:
            return val
    if isinstance(val, dict):
        return {str(k): sanitize_db_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [sanitize_db_value(item) for item in val]
    return val


def _refresh_parent_chunk_locked(
    cursor: Any,
    *,
    parent_chunk_id: str,
    document_id: str,
    edited_by: str,
) -> None:
    """Rebuild a derived parent inside the caller's child-edit transaction."""

    cursor.execute(
        "SELECT original_content FROM document_chunks "
        "WHERE id = :parent_id AND document_id = :document_id FOR UPDATE",
        {"parent_id": parent_chunk_id, "document_id": document_id},
    )
    parent_row = cursor.fetchone()
    if not parent_row:
        raise RuntimeError("Child references a missing parent chunk")
    original = json_mapping(sanitize_db_value(parent_row[0]))
    if not original.get("is_parent_chunk"):
        raise RuntimeError("Child parent reference does not point to a parent chunk")

    cursor.execute(
        "SELECT child.id, child.content, child.page_number "
        "FROM document_chunks child "
        "JOIN document_chunks parent_row "
        "ON parent_row.id = :parent_id "
        "AND parent_row.document_id = child.document_id "
        "AND (parent_row.generation_id = child.generation_id OR "
        "(parent_row.generation_id IS NULL AND child.generation_id IS NULL)) "
        "WHERE child.document_id = :document_id "
        "AND child.parent_chunk_id = parent_row.id "
        "AND NVL(child.is_enabled, 1) = 1 "
        "ORDER BY child.chunk_index",
        {"parent_id": parent_chunk_id, "document_id": document_id},
    )
    children = cursor.fetchall()
    if len(children) < 2:
        # A single child is already the most precise context. Keep the derived
        # parent dormant until at least two enabled children are available.
        cursor.execute(
            "UPDATE document_chunks SET is_enabled = 0, embedding = NULL, "
            "lexical_content = NULL, revision = NVL(revision, 1) + 1, "
            "edited_at = CURRENT_TIMESTAMP, edited_by = :edited_by "
            "WHERE id = :parent_id AND document_id = :document_id",
            {
                "edited_by": edited_by,
                "parent_id": parent_chunk_id,
                "document_id": document_id,
            },
        )
        return

    child_ids = [str(row[0]) for row in children]
    child_pages = list(dict.fromkeys(row[2] for row in children if row[2] is not None))
    content = combine_chunk_texts(str(row[1] or "") for row in children)
    original.update(
        {
            "text": content,
            "child_chunk_ids": child_ids,
            "child_count": len(child_ids),
            "child_pages": child_pages,
            "page_end": child_pages[-1] if child_pages else None,
        }
    )
    chunk_types = _get_special_column_types(cursor, "document_chunks")
    params = {
        "content": content,
        "char_count": len(content),
        "page_number": child_pages[0] if child_pages else None,
        "original_content": _serialize_bind_value(
            original, chunk_types.get("original_content")
        ),
        "edited_by": edited_by,
        "parent_id": parent_chunk_id,
        "document_id": document_id,
    }
    lob_params = {
        name: chunk_types[name]
        for name in ("content", "original_content")
        if chunk_types.get(name) in ORACLE_LOB_TYPES
    }
    _set_lob_input_sizes(cursor, params, lob_params)
    cursor.execute(
        "UPDATE document_chunks SET content = :content, "
        "char_count = :char_count, page_number = :page_number, "
        "original_content = :original_content, embedding = NULL, "
        "lexical_content = NULL, is_enabled = 1, "
        "revision = NVL(revision, 1) + 1, edited_at = CURRENT_TIMESTAMP, "
        "edited_by = :edited_by "
        "WHERE id = :parent_id AND document_id = :document_id",
        params,
    )


def _invalidate_context_groups_for_chunk_locked(
    cursor: Any,
    *,
    chunk_id: str,
    document_id: str,
) -> int:
    """Delete content-sensitive groups containing an edited chunk atomically."""
    cursor.execute(
        "SELECT DISTINCT groups.id FROM context_groups groups "
        "JOIN context_group_members members "
        "ON members.context_group_id = groups.id "
        "WHERE groups.document_id = :document_id "
        "AND members.chunk_id = :chunk_id",
        {"document_id": document_id, "chunk_id": chunk_id},
    )
    group_ids = list(
        dict.fromkeys(str(row[0]) for row in cursor.fetchall() if row and row[0])
    )
    if not group_ids:
        return 0
    if len(group_ids) > 500:
        raise RuntimeError("Edited chunk belongs to an unsafe number of context groups")

    params: Dict[str, Any] = {}
    placeholders = []
    for index, group_id in enumerate(group_ids):
        parameter = f"invalid_group_{index}"
        params[parameter] = group_id
        placeholders.append(f":{parameter}")
    group_filter = ", ".join(placeholders)
    cursor.execute(
        "DELETE FROM context_group_members WHERE context_group_id IN ("
        + group_filter
        + ")",
        params,
    )
    cursor.execute(
        "DELETE FROM context_groups WHERE id IN (" + group_filter + ")",
        params,
    )
    return len(group_ids)


_SEARCH_CHUNK_COLUMNS = (
    "dc.id, dc.document_id, dc.content, dc.chunk_index, dc.created_at, "
    "dc.page_number, dc.char_count, dc.type, dc.original_content, dc.embedding, "
    "dc.section_id, dc.section_path, dc.parent_chunk_id, dc.generation_id, "
    "dc.is_enabled, dc.revision, dc.edited_at, dc.edited_by, dc.auto_metadata, "
    "dc.generated_questions, dc.generated_keywords, dc.toc_path, dc.toc_depth, "
    "dc.toc_parent_path"
)


def fetch_active_document_chunks(document_ids: List[str]) -> List[Dict[str, Any]]:
    """Load active-generation chunk rows; ranking belongs to retrieval modules."""

    normalized_ids = list(
        dict.fromkeys(
            str(value).strip() for value in document_ids if str(value).strip()
        )
    )
    if not normalized_ids:
        return []

    rows: List[Dict[str, Any]] = []
    conn = get_connection()
    try:
        cursor = conn.cursor()
        try:
            # Oracle allows at most 1000 expressions in an IN list. Keep room
            # for future fixed binds and combine deterministic batches locally.
            for batch_start in range(0, len(normalized_ids), 900):
                batch = normalized_ids[batch_start : batch_start + 900]
                placeholders = []
                params = {}
                for index, document_id in enumerate(batch):
                    name = f"search_doc_{index}"
                    placeholders.append(f":{name}")
                    params[name] = document_id
                sql = (
                    f"SELECT {_SEARCH_CHUNK_COLUMNS} "
                    "FROM document_chunks dc "
                    "JOIN project_documents pd ON pd.id = dc.document_id "
                    f"WHERE dc.document_id IN ({', '.join(placeholders)}) "
                    "AND LOWER(NVL(pd.processing_status, 'failed')) = 'completed' "
                    "AND NVL(dc.is_enabled, 1) = 1 "
                    "AND (dc.generation_id = pd.active_generation_id "
                    "OR (dc.generation_id IS NULL "
                    "AND pd.active_generation_id IS NULL)) "
                    "ORDER BY dc.document_id, dc.chunk_index"
                )
                cursor.execute(sql, params)
                columns = [column[0].lower() for column in cursor.description]
                rows.extend(
                    {
                        column: sanitize_db_value(value)
                        for column, value in zip(columns, row, strict=True)
                    }
                    for row in cursor.fetchall()
                )
        finally:
            cursor.close()
    finally:
        conn.close()
    return rows


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Compatibility facade for the independent local-search implementation."""

    return _cosine_similarity(v1, v2)


class OracleResult:
    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data


class ConcurrentChunkUpdateError(RuntimeError):
    """Raised when optimistic chunk revision locking detects stale input."""


from src.services.oracle_rpc_query import (
    OracleRPCQueryBuilder as OracleRPCQueryBuilder,
)
from src.services.oracle_table_query import (
    OracleQueryBuilder as OracleQueryBuilder,
)


class OracleClient:
    """Application-facing client backed exclusively by Oracle Database."""

    def fetch_active_document_chunks(
        self, document_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Expose data loading without embedding retrieval algorithms in the DB adapter."""

        return fetch_active_document_chunks(document_ids)

    def create_project_with_settings(
        self,
        *,
        owner_id: str,
        name: str,
        description: Optional[str],
        settings: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Create a project and its required settings in one transaction."""

        allowed_settings = {
            "embedding_model",
            "rag_strategy",
            "chunks_per_search",
            "final_context_size",
            "similarity_threshold",
            "number_of_queries",
            "reranking_enabled",
            "reranking_model",
            "vector_weight",
            "keyword_weight",
            "metadata_filters",
            "cross_language_enabled",
            "cross_language_targets",
            "source_priority_enabled",
            "auto_enrichment_enabled",
            "auto_question_count",
            "auto_keyword_count",
            "toc_hierarchy_enabled",
            "history_query_rewrite_enabled",
            "history_query_rewrite_max_messages",
            "image_ocr_mode",
        }
        unexpected = set(settings) - allowed_settings
        if unexpected:
            raise ValueError(
                "Unsupported project settings columns: "
                + ", ".join(sorted(str(value) for value in unexpected))
            )

        project = {
            "id": str(uuid.uuid4()),
            "name": str(name),
            "description": description,
            "clerk_id": str(owner_id),
        }
        settings_row = {
            "id": str(uuid.uuid4()),
            "project_id": project["id"],
            **settings,
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                project_params = dict(project)
                _set_lob_input_sizes(
                    cursor,
                    project_params,
                    {"description": "CLOB"},
                )
                cursor.execute(
                    "INSERT INTO projects (id, name, description, clerk_id) "
                    "VALUES (:id, :name, :description, :clerk_id)",
                    project_params,
                )

                settings_columns = list(settings_row)
                settings_params: Dict[str, Any] = {}
                settings_lobs: Dict[str, str] = {}
                for column, value in settings_row.items():
                    column_type = (
                        "CLOB"
                        if column in {"metadata_filters", "cross_language_targets"}
                        else None
                    )
                    settings_params[column] = _serialize_bind_value(
                        value,
                        column_type,
                    )
                    if column_type:
                        settings_lobs[column] = column_type
                _set_lob_input_sizes(cursor, settings_params, settings_lobs)
                cursor.execute(
                    "INSERT INTO project_settings ("
                    + ", ".join(settings_columns)
                    + ") VALUES ("
                    + ", ".join(f":{column}" for column in settings_columns)
                    + ")",
                    settings_params,
                )
                conn.commit()
                return project
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def create_owned_chat(
        self,
        *,
        project_id: str,
        owner_id: str,
        title: str,
    ) -> Optional[Dict[str, Any]]:
        """Create a chat while holding the owned project row against deletion."""

        ownership_params = {
            "project_id": str(project_id),
            "owner_id": str(owner_id),
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT id FROM projects WHERE id = :project_id "
                    "AND clerk_id = :owner_id FOR UPDATE",
                    ownership_params,
                )
                if cursor.fetchone() is None:
                    conn.rollback()
                    return None
                chat = {
                    "id": str(uuid.uuid4()),
                    "title": str(title),
                    "project_id": str(project_id),
                    "clerk_id": str(owner_id),
                }
                cursor.execute(
                    "INSERT INTO chats (id, title, project_id, clerk_id) "
                    "VALUES (:id, :title, :project_id, :clerk_id)",
                    chat,
                )
                conn.commit()
                return chat
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def create_owned_project_document(
        self,
        *,
        project_id: str,
        owner_id: str,
        values: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Insert a document while locking its owned project against deletion."""

        allowed_columns = {
            "filename",
            "s3_key",
            "file_size",
            "file_type",
            "processing_status",
            "task_id",
            "source_type",
            "source_url",
            "processing_details",
            "active_generation_id",
            "auto_metadata",
            "source_priority",
        }
        unexpected = set(values) - allowed_columns
        if unexpected:
            raise ValueError(
                "Unsupported project document columns: "
                + ", ".join(sorted(str(value) for value in unexpected))
            )
        required = {"filename", "s3_key", "file_size", "file_type"}
        if not required.issubset(values):
            raise ValueError("Project document payload is missing required fields")

        ownership_params = {
            "project_id": str(project_id),
            "owner_id": str(owner_id),
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT id FROM projects WHERE id = :project_id "
                    "AND clerk_id = :owner_id FOR UPDATE",
                    ownership_params,
                )
                if cursor.fetchone() is None:
                    conn.rollback()
                    return None

                document = {
                    "id": str(uuid.uuid4()),
                    "project_id": str(project_id),
                    **values,
                    "clerk_id": str(owner_id),
                }
                columns = list(document)
                params: Dict[str, Any] = {}
                lob_params: Dict[str, str] = {}
                lob_columns = {
                    "source_url": "CLOB",
                    "processing_details": "CLOB",
                    "auto_metadata": "CLOB",
                }
                for column, value in document.items():
                    column_type = lob_columns.get(column)
                    params[column] = _serialize_bind_value(value, column_type)
                    if column_type:
                        lob_params[column] = column_type
                _set_lob_input_sizes(cursor, params, lob_params)
                cursor.execute(
                    "INSERT INTO project_documents ("
                    + ", ".join(columns)
                    + ") VALUES ("
                    + ", ".join(f":{column}" for column in columns)
                    + ")",
                    params,
                )
                conn.commit()
                return document
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def create_owned_chat_message(
        self,
        *,
        project_id: str,
        chat_id: str,
        owner_id: str,
        content: str,
        role: str,
        citations: Any = None,
        trace_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Insert a message only while its owned project/chat pair is locked."""

        normalized_role = str(role).strip().lower()
        if normalized_role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported persisted message role: {role!r}")
        message_id = str(uuid.uuid4())
        ownership_params = {
            "project_id": str(project_id),
            "chat_id": str(chat_id),
            "owner_id": str(owner_id),
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT c.id FROM chats c JOIN projects p "
                    "ON p.id = c.project_id "
                    "WHERE c.id = :chat_id AND c.project_id = :project_id "
                    "AND c.clerk_id = :owner_id AND p.clerk_id = :owner_id "
                    "FOR UPDATE OF c.id",
                    ownership_params,
                )
                if cursor.fetchone() is None:
                    conn.rollback()
                    return None

                insert_params = {
                    "id": message_id,
                    "content": str(content),
                    "role": normalized_role,
                    "chat_id": str(chat_id),
                    "owner_id": str(owner_id),
                    "citations": (
                        None
                        if citations is None
                        else json.dumps(citations, ensure_ascii=False)
                    ),
                    "trace_id": str(trace_id) if trace_id else None,
                }
                cursor.setinputsizes(
                    content=oracledb.DB_TYPE_CLOB,
                    citations=oracledb.DB_TYPE_CLOB,
                )
                cursor.execute(
                    "INSERT INTO messages "
                    "(id, content, role, chat_id, clerk_id, citations, trace_id) "
                    "VALUES (:id, :content, :role, :chat_id, :owner_id, "
                    ":citations, :trace_id)",
                    insert_params,
                )
                conn.commit()
                return {
                    "id": message_id,
                    "content": str(content),
                    "role": normalized_role,
                    "chat_id": str(chat_id),
                    "clerk_id": str(owner_id),
                    "citations": citations,
                    "trace_id": str(trace_id) if trace_id else None,
                }
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def update_chunk_with_revision(
        self,
        *,
        chunk_id: str,
        document_id: str,
        expected_revision: int,
        update_values: Dict[str, Any],
        edited_by: str,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically snapshot and update one chunk under an Oracle row lock."""

        allowed_columns = {
            "content",
            "char_count",
            "embedding",
            "lexical_content",
            "original_content",
            "generated_questions",
            "generated_keywords",
            "auto_metadata",
            "is_enabled",
            "edited_at",
            "edited_by",
            "revision",
        }
        values = {
            str(key).lower(): value
            for key, value in update_values.items()
            if str(key).lower() in allowed_columns
        }
        invalidates_structural_links = any(
            column in values for column in ("content", "is_enabled")
        )
        values["revision"] = int(expected_revision) + 1
        values["edited_by"] = edited_by
        if not values:
            raise ValueError("Atomic chunk update payload is empty")

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT * FROM document_chunks "
                    "WHERE id = :chunk_id AND document_id = :document_id "
                    "AND NVL(revision, 1) = :expected_revision FOR UPDATE",
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "expected_revision": int(expected_revision),
                    },
                )
                row = cursor.fetchone()
                if not row:
                    raise ConcurrentChunkUpdateError(
                        "Chunk revision changed before the update acquired its lock"
                    )
                columns = [column[0].lower() for column in cursor.description]
                previous = {
                    column: sanitize_db_value(value)
                    for column, value in zip(columns, row, strict=True)
                }

                chunk_types = _get_special_column_types(cursor, "document_chunks")
                set_clauses = []
                update_params: Dict[str, Any] = {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "expected_revision": int(expected_revision),
                }
                update_lobs: Dict[str, str] = {}
                for index, (column, value) in enumerate(values.items()):
                    parameter = f"atomic_update_{index}"
                    set_clauses.append(f"{column} = :{parameter}")
                    column_type = chunk_types.get(column)
                    update_params[parameter] = _serialize_bind_value(value, column_type)
                    if column_type in ORACLE_LOB_TYPES:
                        update_lobs[parameter] = column_type
                _set_lob_input_sizes(cursor, update_params, update_lobs)
                cursor.execute(
                    "UPDATE document_chunks SET "
                    + ", ".join(set_clauses)
                    + " WHERE id = :chunk_id AND document_id = :document_id "
                    "AND NVL(revision, 1) = :expected_revision",
                    update_params,
                )
                if getattr(cursor, "rowcount", 1) != 1:
                    raise ConcurrentChunkUpdateError(
                        "Chunk revision changed during the atomic update"
                    )

                audit = {
                    "id": str(uuid.uuid4()),
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "revision": int(expected_revision),
                    "content": previous.get("content") or "",
                    "auto_metadata": previous.get("auto_metadata") or {},
                    "is_enabled": previous.get("is_enabled", 1),
                    "edited_by": edited_by,
                    "reason": reason,
                }
                revision_types = _get_special_column_types(
                    cursor, "document_chunk_revisions"
                )
                audit_columns = []
                audit_placeholders = []
                audit_params: Dict[str, Any] = {}
                audit_lobs: Dict[str, str] = {}
                for index, (column, value) in enumerate(audit.items()):
                    parameter = f"atomic_audit_{index}"
                    audit_columns.append(column)
                    audit_placeholders.append(f":{parameter}")
                    column_type = revision_types.get(column)
                    audit_params[parameter] = _serialize_bind_value(value, column_type)
                    if column_type in ORACLE_LOB_TYPES:
                        audit_lobs[parameter] = column_type
                _set_lob_input_sizes(cursor, audit_params, audit_lobs)
                cursor.execute(
                    "INSERT INTO document_chunk_revisions ("
                    + ", ".join(audit_columns)
                    + ") VALUES ("
                    + ", ".join(audit_placeholders)
                    + ")",
                    audit_params,
                )

                if invalidates_structural_links:
                    invalidated_groups = _invalidate_context_groups_for_chunk_locked(
                        cursor,
                        chunk_id=chunk_id,
                        document_id=document_id,
                    )
                    if invalidated_groups:
                        logger.info(
                            "edited_chunk_context_groups_invalidated",
                            chunk_id=chunk_id,
                            document_id=document_id,
                            group_count=invalidated_groups,
                        )

                parent_chunk_id = previous.get("parent_chunk_id")
                if parent_chunk_id:
                    _refresh_parent_chunk_locked(
                        cursor,
                        parent_chunk_id=str(parent_chunk_id),
                        document_id=document_id,
                        edited_by=edited_by,
                    )

                cursor.execute(
                    "SELECT * FROM document_chunks "
                    "WHERE id = :chunk_id AND document_id = :document_id",
                    {"chunk_id": chunk_id, "document_id": document_id},
                )
                updated_row = cursor.fetchone()
                updated_columns = [column[0].lower() for column in cursor.description]
                if not updated_row:
                    raise RuntimeError("Updated chunk disappeared before commit")
                updated = {
                    column: sanitize_db_value(value)
                    for column, value in zip(updated_columns, updated_row, strict=True)
                }
                conn.commit()
                return updated
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def delete_context_groups_for_documents(self, document_ids: List[str]) -> None:
        """Atomically remove context-group links owned by the given documents."""

        normalized_ids = list(
            dict.fromkeys(
                str(value).strip() for value in document_ids if str(value).strip()
            )
        )
        if not normalized_ids:
            return
        if len(normalized_ids) > 500:
            raise ValueError("Too many document IDs for context-group cleanup")

        placeholders = []
        params: Dict[str, Any] = {}
        for index, document_id in enumerate(normalized_ids):
            parameter = f"context_document_{index}"
            placeholders.append(f":{parameter}")
            params[parameter] = document_id
        document_filter = ", ".join(placeholders)

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "DELETE FROM context_group_members WHERE context_group_id IN "
                    "(SELECT id FROM context_groups WHERE document_id IN ("
                    + document_filter
                    + "))",
                    params,
                )
                cursor.execute(
                    "DELETE FROM context_groups WHERE document_id IN ("
                    + document_filter
                    + ")",
                    params,
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def delete_owned_document(
        self,
        *,
        document_id: str,
        project_id: str,
        owner_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Delete one owned document and every derived row in one transaction."""

        params = {
            "document_id": str(document_id),
            "project_id": str(project_id),
            "owner_id": str(owner_id),
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT * FROM project_documents "
                    "WHERE id = :document_id AND project_id = :project_id "
                    "AND clerk_id = :owner_id FOR UPDATE",
                    params,
                )
                row = cursor.fetchone()
                if row is None:
                    conn.rollback()
                    return None
                columns = [column[0].lower() for column in cursor.description]
                document = {
                    column: sanitize_db_value(value)
                    for column, value in zip(columns, row, strict=True)
                }

                statements = (
                    "DELETE FROM context_group_members WHERE context_group_id IN "
                    "(SELECT id FROM context_groups "
                    "WHERE document_id = :document_id)",
                    "DELETE FROM context_groups WHERE document_id = :document_id",
                    "DELETE FROM document_chunk_revisions "
                    "WHERE document_id = :document_id",
                    "DELETE FROM document_chunks WHERE document_id = :document_id",
                    "DELETE FROM spreadsheet_cells WHERE document_id = :document_id",
                    "DELETE FROM spreadsheet_rows WHERE document_id = :document_id",
                )
                for statement in statements:
                    cursor.execute(statement, {"document_id": str(document_id)})
                cursor.execute(
                    "DELETE FROM project_documents "
                    "WHERE id = :document_id AND project_id = :project_id "
                    "AND clerk_id = :owner_id",
                    params,
                )
                if getattr(cursor, "rowcount", 0) != 1:
                    raise RuntimeError(
                        "Owned document disappeared during atomic deletion"
                    )
                conn.commit()
                return document
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def delete_owned_project(
        self,
        *,
        project_id: str,
        owner_id: str,
    ) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Delete an owned project graph in one database transaction."""

        params = {"project_id": str(project_id), "owner_id": str(owner_id)}
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT * FROM projects WHERE id = :project_id "
                    "AND clerk_id = :owner_id FOR UPDATE",
                    params,
                )
                project_row = cursor.fetchone()
                if project_row is None:
                    conn.rollback()
                    return None, []
                project_columns = [
                    column[0].lower() for column in cursor.description
                ]
                project = {
                    column: sanitize_db_value(value)
                    for column, value in zip(
                        project_columns, project_row, strict=True
                    )
                }

                cursor.execute(
                    "SELECT id, s3_key FROM project_documents "
                    "WHERE project_id = :project_id FOR UPDATE",
                    {"project_id": str(project_id)},
                )
                documents = [
                    {
                        "id": sanitize_db_value(row[0]),
                        "s3_key": sanitize_db_value(row[1]),
                    }
                    for row in cursor.fetchall()
                ]

                project_only = {"project_id": str(project_id)}
                statements = (
                    "DELETE FROM context_group_members WHERE context_group_id IN "
                    "(SELECT cg.id FROM context_groups cg "
                    "JOIN project_documents pd ON pd.id = cg.document_id "
                    "WHERE pd.project_id = :project_id)",
                    "DELETE FROM context_groups WHERE document_id IN "
                    "(SELECT id FROM project_documents "
                    "WHERE project_id = :project_id)",
                    "DELETE FROM document_chunk_revisions WHERE document_id IN "
                    "(SELECT id FROM project_documents "
                    "WHERE project_id = :project_id)",
                    "DELETE FROM document_chunks WHERE document_id IN "
                    "(SELECT id FROM project_documents "
                    "WHERE project_id = :project_id)",
                    "DELETE FROM spreadsheet_cells WHERE project_id = :project_id",
                    "DELETE FROM spreadsheet_rows WHERE project_id = :project_id",
                    "DELETE FROM project_documents WHERE project_id = :project_id",
                    "DELETE FROM messages WHERE chat_id IN "
                    "(SELECT id FROM chats WHERE project_id = :project_id)",
                    "DELETE FROM chats WHERE project_id = :project_id",
                    "DELETE FROM project_settings WHERE project_id = :project_id",
                )
                for statement in statements:
                    cursor.execute(statement, project_only)
                cursor.execute(
                    "DELETE FROM projects WHERE id = :project_id "
                    "AND clerk_id = :owner_id",
                    params,
                )
                if getattr(cursor, "rowcount", 0) != 1:
                    raise RuntimeError(
                        "Owned project disappeared during atomic deletion"
                    )
                conn.commit()
                return project, documents
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def delete_owned_chat(
        self,
        *,
        chat_id: str,
        owner_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Delete an owned chat and its messages in one transaction."""

        params = {"chat_id": str(chat_id), "owner_id": str(owner_id)}
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT * FROM chats WHERE id = :chat_id "
                    "AND clerk_id = :owner_id FOR UPDATE",
                    params,
                )
                row = cursor.fetchone()
                if row is None:
                    conn.rollback()
                    return None
                columns = [column[0].lower() for column in cursor.description]
                chat = {
                    column: sanitize_db_value(value)
                    for column, value in zip(columns, row, strict=True)
                }
                cursor.execute(
                    "DELETE FROM messages WHERE chat_id = :chat_id",
                    {"chat_id": str(chat_id)},
                )
                cursor.execute(
                    "DELETE FROM chats WHERE id = :chat_id "
                    "AND clerk_id = :owner_id",
                    params,
                )
                if getattr(cursor, "rowcount", 0) != 1:
                    raise RuntimeError("Owned chat disappeared during atomic deletion")
                conn.commit()
                return chat
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def table(self, table_name: str) -> OracleQueryBuilder:
        return OracleQueryBuilder(table_name)

    def rpc(self, fn_name: str, params: Dict[str, Any]) -> OracleRPCQueryBuilder:
        return OracleRPCQueryBuilder(fn_name, params)


# One shared application client. Import this object from routes, ingestion and
# retrieval code so the active database is explicit at every call site.
oracle = OracleClient()
