"""Oracle-compatible RPC query implementations.

Database/runtime dependencies are resolved lazily through ``oracle_db`` so the
legacy facade and its test monkeypatch contracts remain authoritative.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.config.logging import get_logger
from src.rag.retrieval.neighbor_selection import select_logical_neighbors

if TYPE_CHECKING:
    from src.services.oracle_db import OracleResult

logger = get_logger(__name__)


def _database_module():
    from src.services import oracle_db

    return oracle_db


def _oracle_result(data):
    return _database_module().OracleResult(data)


def get_connection():
    return _database_module().get_connection()


def sanitize_db_value(value):
    return _database_module().sanitize_db_value(value)


def fetch_active_document_chunks(document_ids):
    return _database_module().fetch_active_document_chunks(document_ids)


class OracleRPCQueryBuilder:
    """Wraps RPC function call to allow chainable .execute()."""

    def __init__(self, fn_name: str, params: Dict[str, Any]):
        self.fn_name = fn_name
        self.params = params

    def execute(self) -> OracleResult:
        if self.fn_name in {
            "vector_search_document_chunks",
            "vector_search_document_chunks_filtered",
        }:
            return self._vector_search_document_chunks(
                query_embedding=self.params.get("query_embedding", []),
                filter_document_ids=self.params.get("filter_document_ids", []),
                match_threshold=self.params.get("match_threshold", 0.3),
                chunks_per_search=self.params.get("chunks_per_search", 20),
                metadata_filters=self.params.get("metadata_filters", {}),
            )
        elif self.fn_name in {
            "keyword_search_document_chunks",
            "keyword_search_document_chunks_filtered",
        }:
            return self._keyword_search_document_chunks(
                query_text=self.params.get("query_text", ""),
                filter_document_ids=self.params.get("filter_document_ids", []),
                chunks_per_search=self.params.get("chunks_per_search", 20),
                metadata_filters=self.params.get("metadata_filters", {}),
            )
        elif self.fn_name == "get_neighbor_chunks":
            return self._get_neighbor_chunks(
                document_id=self.params.get("p_document_id"),
                chunk_index=self.params.get("p_chunk_index"),
                chunk_id=self.params.get("p_chunk_id"),
                section_id=self.params.get("p_section_id"),
                radius=self.params.get("p_radius", 1),
                allow_forward_section_transition=bool(
                    self.params.get("p_allow_forward_section_transition", False)
                ),
                forward_only=bool(self.params.get("p_forward_only", False)),
            )
        elif self.fn_name == "get_context_group_members_for_chunks":
            return self._get_context_group_members_for_chunks(
                chunk_ids=self.params.get("p_chunk_ids", []),
            )
        elif self.fn_name == "get_parent_chunk":
            return self._get_parent_chunk(
                document_id=self.params.get("p_document_id"),
                parent_chunk_id=self.params.get("p_parent_chunk_id"),
            )
        elif self.fn_name == "get_parent_chunks_for_children":
            return self._get_parent_chunks_for_children(
                chunk_ids=self.params.get("p_chunk_ids", []),
            )
        elif self.fn_name == "claim_document_ingestion":
            return self._claim_document_ingestion(
                document_id=self.params.get("p_document_id"),
                ingestion_run_id=self.params.get("p_ingestion_run_id"),
            )
        elif self.fn_name == "activate_context_groups_and_generation":
            return self._activate_context_groups_and_generation(
                document_id=self.params.get("p_document_id"),
                new_generation_id=self.params.get("p_new_generation_id"),
                previous_generation_id=self.params.get("p_previous_generation_id"),
                context_groups=self.params.get("p_context_groups", []),
                context_group_members=self.params.get("p_context_group_members", []),
                ingestion_run_id=self.params.get("p_ingestion_run_id"),
            )
        else:
            logger.warning(f"Unknown RPC function called: {self.fn_name}")
            return _oracle_result([])

    def _vector_search_document_chunks(
        self,
        query_embedding: List[float],
        filter_document_ids: List[str],
        match_threshold: float = 0.3,
        chunks_per_search: int = 20,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> OracleResult:
        from src.rag.retrieval.local_search import rank_vector_chunks
        from src.rag.retrieval.metadata import filter_chunks

        logger.warning(
            "legacy_oracle_vector_rpc_used",
            recommendation="Use retrieval.local_search through OracleClient.fetch_active_document_chunks",
        )
        rows = fetch_active_document_chunks(filter_document_ids)
        if metadata_filters:
            rows = filter_chunks(rows, metadata_filters)
        return _oracle_result(
            rank_vector_chunks(
                rows,
                query_embedding,
                limit=chunks_per_search,
                threshold=match_threshold,
            )
        )

    def _keyword_search_document_chunks(
        self,
        query_text: str,
        filter_document_ids: List[str],
        chunks_per_search: int = 20,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> OracleResult:
        from src.rag.retrieval.local_search import rank_keyword_chunks
        from src.rag.retrieval.metadata import filter_chunks

        logger.warning(
            "legacy_oracle_keyword_rpc_used",
            recommendation="Use retrieval.local_search through OracleClient.fetch_active_document_chunks",
        )
        rows = fetch_active_document_chunks(filter_document_ids)
        if metadata_filters:
            rows = filter_chunks(rows, metadata_filters)
        return _oracle_result(
            rank_keyword_chunks(rows, query_text, limit=chunks_per_search)
        )

    def _get_neighbor_chunks(
        self,
        document_id: str,
        chunk_index: Optional[int],
        chunk_id: Optional[str] = None,
        section_id: Optional[str] = None,
        radius: int = 1,
        allow_forward_section_transition: bool = False,
        forward_only: bool = False,
    ) -> OracleResult:
        if not document_id or (chunk_index is None and not chunk_id):
            return _oracle_result([])
        try:
            safe_radius = max(0, min(8, int(radius)))
            target_index = int(chunk_index) if chunk_index is not None else None
        except (TypeError, ValueError):
            return _oracle_result([])
        if safe_radius == 0:
            return _oracle_result([])

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                target_predicate = (
                    "dc.id = :target_id" if chunk_id else "dc.chunk_index = :target_idx"
                )
                target_params = {"doc_id": document_id}
                if chunk_id:
                    target_params["target_id"] = str(chunk_id)
                else:
                    target_params["target_idx"] = target_index
                cursor.execute(
                    "SELECT dc.page_number, dc.section_id, dc.chunk_index "
                    "FROM document_chunks dc "
                    "JOIN project_documents pd ON pd.id = dc.document_id "
                    f"WHERE dc.document_id = :doc_id AND {target_predicate} "
                    "AND NVL(dc.is_enabled, 1) = 1 "
                    "AND (dc.generation_id = pd.active_generation_id OR (dc.generation_id IS NULL AND pd.active_generation_id IS NULL)) "
                    "FETCH FIRST 1 ROWS ONLY",
                    target_params,
                )
                target = cursor.fetchone()
                if not target:
                    return _oracle_result([])
                target_page = target[0] if target else None
                target_index = int(target[2])
                # The stored active-generation row is authoritative. The RPC
                # argument is retained only for legacy rows missing section_id.
                effective_section = (target[1] if target else None) or section_id

                sql = (
                    "SELECT dc.* FROM document_chunks dc "
                    "JOIN project_documents pd ON pd.id = dc.document_id "
                    "WHERE dc.document_id = :doc_id "
                    "AND dc.chunk_index != :target_idx "
                    "AND NVL(dc.is_enabled, 1) = 1 "
                    "AND (dc.generation_id = pd.active_generation_id OR (dc.generation_id IS NULL AND pd.active_generation_id IS NULL)) "
                )
                params = {"doc_id": document_id, "target_idx": target_index}
                if allow_forward_section_transition:
                    if forward_only:
                        sql += (
                            "AND dc.chunk_index > :target_idx "
                            "AND dc.chunk_index <= :max_neighbor_idx "
                        )
                        params["max_neighbor_idx"] = target_index + safe_radius
                    else:
                        sql += (
                            "AND dc.chunk_index BETWEEN :min_neighbor_idx "
                            "AND :max_neighbor_idx "
                        )
                        params["min_neighbor_idx"] = target_index - safe_radius
                        params["max_neighbor_idx"] = target_index + safe_radius
                else:
                    # Radius is a reading-order distance, not merely the number
                    # of rows to pick from an arbitrarily long section/page.
                    # Apply it in Oracle to avoid loading an entire document and
                    # enforce it again in the caller as a defense in depth.
                    sql += (
                        "AND dc.chunk_index BETWEEN :min_neighbor_idx "
                        "AND :max_neighbor_idx "
                    )
                    params["min_neighbor_idx"] = target_index - safe_radius
                    params["max_neighbor_idx"] = target_index + safe_radius
                    if effective_section:
                        sql += "AND dc.section_id = :sec_id "
                        params["sec_id"] = effective_section
                    elif target_page is not None:
                        sql += "AND dc.page_number = :target_page "
                        params["target_page"] = target_page

                sql += "ORDER BY dc.chunk_index ASC"
                cursor.execute(sql, params)
                columns = [col[0].lower() for col in cursor.description]

                rows = []
                for row in cursor.fetchall():
                    row_dict = {}
                    for col_name, val in zip(columns, row, strict=True):
                        row_dict[col_name] = sanitize_db_value(val)
                    rows.append(row_dict)

                rows = select_logical_neighbors(
                    rows,
                    target_index=target_index,
                    target_page=target_page,
                    radius=safe_radius,
                    target_section=effective_section,
                    allow_forward_section_transition=(allow_forward_section_transition),
                    forward_only=forward_only,
                )
                return _oracle_result(rows)
            finally:
                cursor.close()
        finally:
            conn.close()

    def _get_context_group_members_for_chunks(
        self,
        chunk_ids: List[str],
    ) -> OracleResult:
        if not chunk_ids:
            return _oracle_result([])
        if len(chunk_ids) > 200:
            raise ValueError("Too many context-group chunk IDs requested")

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                placeholders = []
                params: Dict[str, Any] = {}
                for index, chunk_id in enumerate(chunk_ids):
                    name = f"group_chunk_{index}"
                    placeholders.append(f":{name}")
                    params[name] = chunk_id
                sql = f"""
                    SELECT
                        dc.id,
                        dc.document_id,
                        dc.content,
                        dc.chunk_index,
                        dc.created_at,
                        dc.page_number,
                        dc.char_count,
                        dc.type,
                        dc.original_content,
                        dc.embedding,
                        dc.section_id,
                        dc.section_path,
                        dc.parent_chunk_id,
                        member_cgm.role AS "_relation_role",
                        member_cgm.relation_reason AS "_relation_reason",
                        member_cgm.relation_score AS "_relation_score",
                        cgm.chunk_id AS "_original_query_chunk_id",
                        g.id AS "_context_group_id"
                    FROM context_group_members cgm
                    JOIN context_groups g
                      ON g.id = cgm.context_group_id
                    JOIN context_group_members member_cgm
                      ON member_cgm.context_group_id = g.id
                    JOIN document_chunks dc
                      ON dc.id = member_cgm.chunk_id
                    JOIN project_documents pd
                      ON pd.id = g.document_id
                    WHERE cgm.chunk_id IN ({', '.join(placeholders)})
                      AND member_cgm.chunk_id <> cgm.chunk_id
                      AND dc.document_id = g.document_id
                      AND NVL(dc.is_enabled, 1) = 1
                      AND ((dc.generation_id = g.generation_id) OR (dc.generation_id IS NULL AND g.generation_id IS NULL))
                      AND ((g.generation_id = pd.active_generation_id) OR (g.generation_id IS NULL AND pd.active_generation_id IS NULL))
                """
                cursor.execute(sql, params)
                columns = [column[0].lower() for column in cursor.description]
                return _oracle_result(
                    [
                        {
                            column: sanitize_db_value(value)
                            for column, value in zip(columns, row, strict=True)
                        }
                        for row in cursor.fetchall()
                    ]
                )
            finally:
                cursor.close()
        finally:
            conn.close()

    def _get_parent_chunks_for_children(
        self,
        chunk_ids: List[str],
    ) -> OracleResult:
        normalized_ids = list(
            dict.fromkeys(
                str(value).strip() for value in chunk_ids if str(value).strip()
            )
        )
        if not normalized_ids:
            return _oracle_result([])
        if len(normalized_ids) > 200:
            raise ValueError("Too many child chunk IDs requested")

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                placeholders = []
                params: Dict[str, Any] = {}
                for index, chunk_id in enumerate(normalized_ids):
                    name = f"parent_child_{index}"
                    placeholders.append(f":{name}")
                    params[name] = chunk_id
                sql = f"""
                    SELECT
                        parent.*,
                        child.id AS "_retrieved_child_id"
                    FROM document_chunks child
                    JOIN document_chunks parent
                      ON parent.id = child.parent_chunk_id
                     AND parent.document_id = child.document_id
                     AND (
                          parent.generation_id = child.generation_id
                          OR (
                              parent.generation_id IS NULL
                              AND child.generation_id IS NULL
                          )
                     )
                    JOIN project_documents pd
                      ON pd.id = child.document_id
                    WHERE child.id IN ({', '.join(placeholders)})
                      AND NVL(child.is_enabled, 1) = 1
                      AND NVL(parent.is_enabled, 1) = 1
                      AND (
                          child.generation_id = pd.active_generation_id
                          OR (
                              child.generation_id IS NULL
                              AND pd.active_generation_id IS NULL
                          )
                      )
                    ORDER BY child.chunk_index
                """
                cursor.execute(sql, params)
                columns = [column[0].lower() for column in cursor.description]
                return _oracle_result(
                    [
                        {
                            column: sanitize_db_value(value)
                            for column, value in zip(columns, row, strict=True)
                        }
                        for row in cursor.fetchall()
                    ]
                )
            finally:
                cursor.close()
        finally:
            conn.close()

    def _get_parent_chunk(
        self,
        document_id: str,
        parent_chunk_id: str,
    ) -> OracleResult:
        if not document_id or not parent_chunk_id:
            return _oracle_result([])
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT dc.* FROM document_chunks dc "
                    "JOIN project_documents pd ON pd.id = dc.document_id "
                    "WHERE dc.document_id = :doc_id AND dc.id = :parent_id "
                    "AND NVL(dc.is_enabled, 1) = 1 "
                    "AND (dc.generation_id = pd.active_generation_id OR (dc.generation_id IS NULL AND pd.active_generation_id IS NULL))",
                    {"doc_id": document_id, "parent_id": parent_chunk_id},
                )
                columns = [column[0].lower() for column in cursor.description]
                return _oracle_result(
                    [
                        {
                            column: sanitize_db_value(value)
                            for column, value in zip(columns, row, strict=True)
                        }
                        for row in cursor.fetchall()
                    ]
                )
            finally:
                cursor.close()
        finally:
            conn.close()

    def _claim_document_ingestion(
        self,
        document_id: str,
        ingestion_run_id: str,
    ) -> OracleResult:
        """Atomically grant one worker ownership of a document ingestion run."""

        if not document_id or not ingestion_run_id:
            return _oracle_result([{"claimed": False}])
        active_statuses = {
            "processing",
            "partitioning",
            "chunking",
            "summarising",
            "summarizing",
            "vectorization",
            "vectorizing",
        }
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT active_generation_id, ingestion_run_id, "
                    "processing_status FROM project_documents "
                    "WHERE id = :document_id FOR UPDATE",
                    {"document_id": str(document_id)},
                )
                row = cursor.fetchone()
                if row is None:
                    conn.rollback()
                    return _oracle_result([{"claimed": False, "missing": True}])
                current_generation, current_run, current_status = row
                normalized_status = str(current_status or "").strip().casefold()
                if (
                    normalized_status in active_statuses
                    and str(current_run or "") != str(ingestion_run_id)
                ):
                    conn.rollback()
                    return _oracle_result(
                        [
                            {
                                "claimed": False,
                                "current_ingestion_run_id": current_run,
                                "current_status": current_status,
                                "current_active_generation_id": current_generation,
                            }
                        ]
                    )
                cursor.execute(
                    "UPDATE project_documents SET ingestion_run_id = :run_id, "
                    "processing_status = 'processing', "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = :document_id",
                    {
                        "run_id": str(ingestion_run_id),
                        "document_id": str(document_id),
                    },
                )
                conn.commit()
                return _oracle_result(
                    [
                        {
                            "claimed": True,
                            "current_ingestion_run_id": str(ingestion_run_id),
                            "current_status": "processing",
                            "current_active_generation_id": current_generation,
                        }
                    ]
                )
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def _activate_context_groups_and_generation(
        self,
        document_id: str,
        new_generation_id: str,
        previous_generation_id: Optional[str] = None,
        context_groups: Optional[List[Dict[str, Any]]] = None,
        context_group_members: Optional[List[Dict[str, Any]]] = None,
        ingestion_run_id: Optional[str] = None,
    ) -> OracleResult:
        if not document_id or not new_generation_id:
            return _oracle_result(
                [{"activated": False, "current_active_generation_id": None}]
            )

        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT active_generation_id, ingestion_run_id "
                    "FROM project_documents WHERE id = :1 FOR UPDATE",
                    [document_id],
                )
                row = cursor.fetchone()
                if row is None:
                    conn.rollback()
                    return _oracle_result(
                        [{"activated": False, "current_active_generation_id": None}]
                    )
                current_active = row[0] if row else None
                current_run = row[1] if row else None

                if ingestion_run_id and str(current_run or "") != str(
                    ingestion_run_id
                ):
                    conn.rollback()
                    return _oracle_result(
                        [
                            {
                                "activated": False,
                                "current_active_generation_id": current_active,
                                "current_ingestion_run_id": current_run,
                            }
                        ]
                    )

                # CAS Validation
                if (current_active is None and previous_generation_id is not None) or (
                    current_active is not None
                    and current_active != previous_generation_id
                ):
                    conn.rollback()
                    return _oracle_result(
                        [
                            {
                                "activated": False,
                                "current_active_generation_id": current_active,
                            }
                        ]
                    )

                group_ids = {
                    str(group.get("id"))
                    for group in (context_groups or [])
                    if group.get("id")
                }
                if len(group_ids) != len(context_groups or []):
                    raise ValueError("Context groups require unique IDs")

                # Upsert Context Groups. Ownership always comes from the locked
                # document, never from caller-controlled JSON values.
                for g in context_groups or []:
                    gid = g.get("id")
                    if g.get("document_id") not in (None, document_id):
                        raise ValueError("Context group document mismatch")
                    if g.get("generation_id") not in (None, new_generation_id):
                        raise ValueError("Context group generation mismatch")
                    if gid:
                        cursor.execute(
                            "SELECT document_id FROM context_groups WHERE id = :1",
                            [gid],
                        )
                        existing_group = cursor.fetchone()
                        if existing_group and str(existing_group[0]) != str(
                            document_id
                        ):
                            raise ValueError(
                                "Context group ID is owned by another document"
                            )
                        cursor.execute(
                            "MERGE INTO context_groups target "
                            "USING (SELECT :1 AS id, :2 AS document_id, :3 AS generation_id FROM dual) src "
                            "ON (target.id = src.id) "
                            "WHEN MATCHED THEN UPDATE SET target.generation_id = src.generation_id "
                            "WHEN NOT MATCHED THEN INSERT (id, document_id, generation_id) VALUES (src.id, src.document_id, src.generation_id)",
                            [gid, document_id, new_generation_id],
                        )

                # Upsert Context Group Members
                for m in context_group_members or []:
                    cg_id = m.get("context_group_id")
                    cid = m.get("chunk_id")
                    role = m.get("role")
                    reason = m.get("relation_reason")
                    score = m.get("relation_score", 1.0)
                    if cg_id and cid:
                        if str(cg_id) not in group_ids:
                            raise ValueError(
                                "Context group member references an unknown group"
                            )
                        cursor.execute(
                            "SELECT COUNT(*) FROM document_chunks "
                            "WHERE id = :1 AND document_id = :2 AND generation_id = :3",
                            [cid, document_id, new_generation_id],
                        )
                        if int(cursor.fetchone()[0]) != 1:
                            raise ValueError(
                                "Context group member references an invalid chunk"
                            )
                        cursor.execute(
                            "MERGE INTO context_group_members target "
                            "USING (SELECT :1 AS context_group_id, :2 AS chunk_id, :3 AS role, :4 AS relation_reason, :5 AS relation_score FROM dual) src "
                            "ON (target.context_group_id = src.context_group_id AND target.chunk_id = src.chunk_id) "
                            "WHEN MATCHED THEN UPDATE SET target.role = src.role, target.relation_reason = src.relation_reason, target.relation_score = src.relation_score "
                            "WHEN NOT MATCHED THEN INSERT (context_group_id, chunk_id, role, relation_reason, relation_score) "
                            "VALUES (src.context_group_id, src.chunk_id, src.role, src.relation_reason, src.relation_score)",
                            [cg_id, cid, role, reason, score],
                        )

                # Activate Generation
                cursor.execute(
                    "UPDATE project_documents SET active_generation_id = :1, updated_at = CURRENT_TIMESTAMP WHERE id = :2",
                    [new_generation_id, document_id],
                )

                # Cleanup previous generation context groups
                if previous_generation_id:
                    cursor.execute(
                        "DELETE FROM context_group_members WHERE context_group_id IN "
                        "(SELECT id FROM context_groups "
                        "WHERE document_id = :1 AND generation_id = :2)",
                        [document_id, previous_generation_id],
                    )
                    cursor.execute(
                        "DELETE FROM context_groups WHERE document_id = :1 AND generation_id = :2",
                        [document_id, previous_generation_id],
                    )
                else:
                    cursor.execute(
                        "DELETE FROM context_group_members WHERE context_group_id IN "
                        "(SELECT id FROM context_groups "
                        "WHERE document_id = :1 AND generation_id IS NULL)",
                        [document_id],
                    )
                    cursor.execute(
                        "DELETE FROM context_groups WHERE document_id = :1 AND generation_id IS NULL",
                        [document_id],
                    )

                conn.commit()
                return _oracle_result(
                    [
                        {
                            "activated": True,
                            "current_active_generation_id": new_generation_id,
                        }
                    ]
                )
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()
