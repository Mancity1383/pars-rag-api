"""Chainable Oracle table-query builder implementation."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from src.services.oracle_contracts import ORACLE_LOB_TYPES, SQL_IDENTIFIER_PATTERN

if TYPE_CHECKING:
    from src.services.oracle_db import OracleResult


def _database_module():
    from src.services import oracle_db

    return oracle_db


def _oracle_result(data):
    return _database_module().OracleResult(data)


def get_connection():
    return _database_module().get_connection()


def sanitize_db_value(value):
    return _database_module().sanitize_db_value(value)


def _get_special_column_types(cursor, table_name):
    return _database_module()._get_special_column_types(cursor, table_name)


def _serialize_bind_value(value, column_type=None):
    return _database_module()._serialize_bind_value(value, column_type)


def _set_lob_input_sizes(cursor, params, lob_params):
    return _database_module()._set_lob_input_sizes(cursor, params, lob_params)


def _validated_identifier(value, *, field):
    return _database_module()._validated_identifier(value, field=field)


def _validated_select_columns(columns):
    return _database_module()._validated_select_columns(columns)


class OracleQueryBuilder:
    """Chainable query builder for the project's Oracle persistence layer."""

    def __init__(self, table_name: str):
        self.table_name = _validated_identifier(table_name, field="table name")
        self.where_conditions: List[str] = []
        self.params: Dict[str, Any] = {}
        self.param_counter = 0
        self.select_columns = "*"
        self.order_clause = ""
        self.limit_count: Optional[int] = None
        self.action = "select"  # select, insert, upsert, update, delete
        self.insert_data: Optional[Dict[str, Any] | List[Dict[str, Any]]] = None
        self.upsert_data: Optional[Dict[str, Any] | List[Dict[str, Any]]] = None
        self.upsert_conflict_columns: Tuple[str, ...] = ("id",)
        self.update_data: Optional[Dict[str, Any]] = None

    def _next_param(self, val: Any) -> str:
        self.param_counter += 1
        p_name = f"p{self.param_counter}"
        self.params[p_name] = val
        return f":{p_name}"

    def select(self, columns: str = "*"):
        self.action = "select"
        self.select_columns = _validated_select_columns(columns)
        return self

    def insert(self, data: Dict[str, Any] | List[Dict[str, Any]]):
        self.action = "insert"
        self.insert_data = data
        return self

    def upsert(
        self,
        data: Dict[str, Any] | List[Dict[str, Any]],
        on_conflict: str = "id",
    ):
        """Insert or update rows atomically using an Oracle MERGE statement."""
        conflict_columns = tuple(
            column.strip().lower()
            for column in on_conflict.split(",")
            if column.strip()
        )
        if not conflict_columns or any(
            not SQL_IDENTIFIER_PATTERN.fullmatch(column)
            for column in conflict_columns
        ):
            raise ValueError(f"Invalid upsert conflict columns: {on_conflict!r}")
        self.action = "upsert"
        self.upsert_data = data
        self.upsert_conflict_columns = conflict_columns
        return self

    def update(self, data: Dict[str, Any]):
        self.action = "update"
        self.update_data = data
        return self

    def delete(self):
        self.action = "delete"
        return self

    def eq(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} = {p_var}")
        return self

    def neq(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} != {p_var}")
        return self

    def is_(self, column: str, value: Any):
        col = _validated_identifier(column, field="filter column")
        if value is None or str(value).lower() in ("null", "none"):
            self.where_conditions.append(f"{col} IS NULL")
        else:
            self.where_conditions.append(f"{col} IS NOT NULL")
        return self

    def gt(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} > {p_var}")
        return self

    def gte(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} >= {p_var}")
        return self

    def lt(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} < {p_var}")
        return self

    def lte(self, column: str, value: Any):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(value)
        self.where_conditions.append(f"{column} <= {p_var}")
        return self

    def like(self, column: str, pattern: str):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(pattern)
        self.where_conditions.append(f"{column} LIKE {p_var}")
        return self

    def ilike(self, column: str, pattern: str):
        column = _validated_identifier(column, field="filter column")
        p_var = self._next_param(pattern)
        self.where_conditions.append(f"LOWER({column}) LIKE LOWER({p_var})")
        return self

    def in_(self, column: str, values: List[Any]):
        column = _validated_identifier(column, field="filter column")
        if values:
            placeholders = []
            for v in values:
                placeholders.append(self._next_param(v))
            self.where_conditions.append(f"{column} IN ({', '.join(placeholders)})")
        else:
            self.where_conditions.append("1 = 0")
        return self

    def order(self, column: str, desc: bool = False):
        column = _validated_identifier(column, field="order column")
        direction = "DESC" if desc else "ASC"
        self.order_clause = f"ORDER BY {column} {direction}"
        return self

    def limit(self, count: int):
        """Apply a validated Oracle row limit to a select query."""

        value = int(count)
        if value < 1 or value > 10_000:
            raise ValueError("Query limit must be between 1 and 10000")
        self.limit_count = value
        return self

    def execute(self) -> OracleResult:
        if self.action == "select":
            return self._execute_select()
        elif self.action == "insert":
            return self._execute_insert()
        elif self.action == "upsert":
            return self._execute_upsert()
        elif self.action == "update":
            return self._execute_update()
        elif self.action == "delete":
            return self._execute_delete()
        else:
            return _oracle_result([])

    def _execute_select(self) -> OracleResult:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                sql = f"SELECT {self.select_columns} FROM {self.table_name}"
                if self.where_conditions:
                    sql += " WHERE " + " AND ".join(self.where_conditions)
                if self.order_clause:
                    sql += " " + self.order_clause
                if self.limit_count is not None:
                    sql += f" FETCH FIRST {self.limit_count} ROWS ONLY"

                cursor.execute(sql, self.params)
                columns = [col[0].lower() for col in cursor.description]

                rows = []
                for row in cursor.fetchall():
                    row_dict = {}
                    for col_name, val in zip(columns, row, strict=True):
                        row_dict[col_name] = sanitize_db_value(val)
                    rows.append(row_dict)
                return _oracle_result(rows)
            finally:
                cursor.close()
        finally:
            conn.close()

    def _execute_insert(self) -> OracleResult:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                data = self.insert_data
                items = data if isinstance(data, list) else [data]
                inserted_rows = []
                special_columns = _get_special_column_types(
                    cursor,
                    self.table_name,
                )

                cursor.execute(
                    "SELECT column_name FROM user_tab_columns WHERE table_name = :tname",
                    {"tname": self.table_name.upper()},
                )
                valid_cols = set(row[0].lower() for row in cursor.fetchall())

                for item in items:
                    if not isinstance(item, dict) or not item:
                        raise ValueError("Insert rows must be non-empty dictionaries")
                    row_data = {
                        _validated_identifier(key, field="insert column"): value
                        for key, value in item.items()
                    }
                    if "id" not in row_data:
                        row_data["id"] = str(uuid.uuid4())

                    if valid_cols:
                        filtered_items = [
                            (k, v)
                            for k, v in row_data.items()
                            if k.lower() in valid_cols
                        ]
                    else:
                        filtered_items = list(row_data.items())
                    if not filtered_items:
                        raise ValueError(
                            f"Insert row has no columns in table {self.table_name}"
                        )

                    ordered_items = sorted(
                        filtered_items,
                        key=lambda pair: special_columns.get(pair[0].lower())
                        in ORACLE_LOB_TYPES,
                    )
                    cols = []
                    vals = []
                    params = {}
                    lob_params = {}

                    for idx, (key, value) in enumerate(ordered_items):
                        column_name = key.lower()
                        param_name = f"val_{idx}"
                        cols.append(column_name)
                        vals.append(f":{param_name}")
                        column_type = special_columns.get(column_name)
                        params[param_name] = _serialize_bind_value(
                            value,
                            column_type,
                        )
                        if column_type in ORACLE_LOB_TYPES:
                            lob_params[param_name] = column_type

                    sql = (
                        f"INSERT INTO {self.table_name} ({', '.join(cols)}) "
                        f"VALUES ({', '.join(vals)})"
                    )
                    _set_lob_input_sizes(cursor, params, lob_params)
                    cursor.execute(sql, params)
                    inserted_rows.append(row_data)

                conn.commit()
                return _oracle_result(inserted_rows)
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def _execute_upsert(self) -> OracleResult:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                data = self.upsert_data
                items = data if isinstance(data, list) else [data]
                merged_rows = []
                special_columns = _get_special_column_types(
                    cursor,
                    self.table_name,
                )
                cursor.execute(
                    "SELECT column_name FROM user_tab_columns WHERE table_name = :tname",
                    {"tname": self.table_name.upper()},
                )
                valid_columns = {str(row[0]).lower() for row in cursor.fetchall()}

                for item in items:
                    row_data = dict(item or {})
                    if "id" not in row_data:
                        row_data["id"] = str(uuid.uuid4())
                    normalized_data = {
                        str(key).lower(): value
                        for key, value in row_data.items()
                        if not valid_columns or str(key).lower() in valid_columns
                    }
                    missing_conflicts = [
                        column
                        for column in self.upsert_conflict_columns
                        if column not in normalized_data
                    ]
                    if missing_conflicts:
                        raise ValueError(
                            "Upsert rows are missing conflict columns: "
                            f"{missing_conflicts}"
                        )

                    ordered_items = sorted(
                        normalized_data.items(),
                        key=lambda pair: special_columns.get(pair[0])
                        in ORACLE_LOB_TYPES,
                    )
                    params = {}
                    lob_params = {}
                    source_parts = []
                    columns = []
                    for index, (column, value) in enumerate(ordered_items):
                        if not SQL_IDENTIFIER_PATTERN.fullmatch(column):
                            raise ValueError(f"Invalid upsert column: {column!r}")
                        param_name = f"merge_{index}"
                        column_type = special_columns.get(column)
                        params[param_name] = _serialize_bind_value(
                            value,
                            column_type,
                        )
                        if column_type in ORACLE_LOB_TYPES:
                            lob_params[param_name] = column_type
                        source_parts.append(f":{param_name} AS {column}")
                        columns.append(column)

                    match_clause = " AND ".join(
                        f"target.{column} = source.{column}"
                        for column in self.upsert_conflict_columns
                    )
                    update_columns = [
                        column
                        for column in columns
                        if column not in self.upsert_conflict_columns
                    ]
                    sql = (
                        f"MERGE INTO {self.table_name} target "
                        f"USING (SELECT {', '.join(source_parts)} FROM dual) source "
                        f"ON ({match_clause}) "
                    )
                    if update_columns:
                        assignments = ", ".join(
                            f"target.{column} = source.{column}"
                            for column in update_columns
                        )
                        sql += f"WHEN MATCHED THEN UPDATE SET {assignments} "
                    sql += (
                        f"WHEN NOT MATCHED THEN INSERT ({', '.join(columns)}) "
                        "VALUES ("
                        + ", ".join(f"source.{column}" for column in columns)
                        + ")"
                    )
                    _set_lob_input_sizes(cursor, params, lob_params)
                    cursor.execute(sql, params)
                    merged_rows.append(row_data)

                conn.commit()
                return _oracle_result(merged_rows)
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def _execute_update(self) -> OracleResult:
        if not self.where_conditions:
            raise ValueError("Refusing unbounded Oracle update")
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                data = self.update_data or {}
                if not data:
                    raise ValueError("Update payload must not be empty")
                set_clauses = []
                params = dict(self.params)
                special_columns = _get_special_column_types(
                    cursor,
                    self.table_name,
                )
                lob_params = {}

                for idx, (key, value) in enumerate(data.items()):
                    column_name = _validated_identifier(key, field="update column")
                    param_name = f"upd_{idx}"
                    set_clauses.append(f"{column_name} = :{param_name}")
                    column_type = special_columns.get(column_name)
                    params[param_name] = _serialize_bind_value(
                        value,
                        column_type,
                    )
                    if column_type in ORACLE_LOB_TYPES:
                        lob_params[param_name] = column_type

                sql = f"UPDATE {self.table_name} SET {', '.join(set_clauses)}"
                if self.where_conditions:
                    sql += " WHERE " + " AND ".join(self.where_conditions)

                _set_lob_input_sizes(cursor, params, lob_params)
                cursor.execute(sql, params)

                select_sql = f"SELECT * FROM {self.table_name}"
                if self.where_conditions:
                    select_sql += " WHERE " + " AND ".join(self.where_conditions)

                cursor.execute(select_sql, self.params)
                columns = [col[0].lower() for col in cursor.description]
                rows = []
                for row in cursor.fetchall():
                    row_dict = {}
                    for col_name, val in zip(columns, row, strict=True):
                        row_dict[col_name] = sanitize_db_value(val)
                    rows.append(row_dict)
                conn.commit()
                return _oracle_result(rows)
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()

    def _execute_delete(self) -> OracleResult:
        if not self.where_conditions:
            raise ValueError("Refusing unbounded Oracle delete")
        conn = get_connection()
        try:
            cursor = conn.cursor()
            try:
                select_sql = f"SELECT * FROM {self.table_name}"
                if self.where_conditions:
                    select_sql += " WHERE " + " AND ".join(self.where_conditions)

                cursor.execute(select_sql, self.params)
                columns = [col[0].lower() for col in cursor.description]
                deleted_rows = []
                for row in cursor.fetchall():
                    row_dict = {}
                    for col_name, val in zip(columns, row, strict=True):
                        row_dict[col_name] = sanitize_db_value(val)
                    deleted_rows.append(row_dict)

                sql = f"DELETE FROM {self.table_name}"
                if self.where_conditions:
                    sql += " WHERE " + " AND ".join(self.where_conditions)

                cursor.execute(sql, self.params)
                conn.commit()
                return _oracle_result(deleted_rows)
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
        finally:
            conn.close()
